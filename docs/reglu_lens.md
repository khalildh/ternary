# ReGLU lens: exact interpretability for the recurrent ReGLU toy

Tools for the 5.9M-gate circuit of [the recurrent ReGLU paper](paper/recurrent_reglu.md): a trained d128/L4 integer
transformer, its decoding loop and cache, the actor runtime and the addition skill, run as one ±1 ReGLU program per
microtick. Every tool works on the **shipped** inline archive (`examples/weights/recurrent_reglu/inline.npz`). Every
intervention is an exact replay, and every attribution is an exact integer identity. Code:
[tfs/reglu_lens.py](../tfs/reglu_lens.py) (provenance, executor, patching, attribution),
[tfs/reglu_lens.c](../tfs/reglu_lens.c) (the wire-bank executor), [tfs/reglu_lens_case.py](../tfs/reglu_lens_case.py)
(the case study), [tfs/reglu_lens_view.py](../tfs/reglu_lens_view.py) (the viewer). Tests:
[tests/test_reglu_lens.py](../tests/test_reglu_lens.py). The tools are in Python, not tern, because they drive the
NumPy lowering, the `.npz` archives and a ctypes executor, none of which tern can load.

```sh
uv run python -m tfs.reglu_weights                  # the archives
uv run python -m tfs.reglu_lens provenance           # build/reglu_lens/inline/{provenance.npz,nodes.json}, ~10 s
uv run python -m tfs.reglu_lens_case                 # build/reglu_lens/case/{case_study.json,viewer.html}, ~5 min
uv run pytest -n0 -q tests/test_reglu_lens.py        # 5 tests, ~8 s
```

The provenance step rebuilds the graphs from the local build products of PRs #377–#381: the checkpoint, the actor
data, and the clock, phase and arithmetic nets. These are not in git; `REGLU_LENS_<NAME>` overrides each path
(`SOURCES` in `reglu_lens.py`). Everything else needs only the archive and the sidecar.

## 1. Provenance

**The lowering keeps no names.** The tensor graph's nodes are `n0 … n877`, and `lower_reglu.lower` allocates wires
without recording their origin. Provenance is recovered in three steps:

1. Rebuild the base recurrent graph (`recurrent_actor.compile_graph`) and the arithmetic graph
   (`lower_arithmetic.lower`), each through a recording `Graph` subclass. For each op, the recorder notes the
   statement in `compile_graph` that created it (found with `ast` and the frame's instruction position), the variable
   it assigns, and, for the arithmetic stage, the source node and the arithmetic circuit (`div32`, `sqrt63`, `exp`, …).
   Both rebuilt graphs are identical to the stored ones (nodes, outputs, observers, constants).
2. `lower_reglu.lower(..., provenance={})`: a new optional argument. It records each source node's span of builder
   wires and its output wires, and `Builder.finish` keeps the map from final to builder wires. With or without the
   argument the program is the same.
3. Map every final gate to the node whose span allocated it. Map its element index in that node's output tensor when
   the gate is an output element, and leave it at -1 when the gate is internal to the op.

**Invariant.** The rebuilt programs hash to `manifest.json`'s `program_sha256` for all three modes (inline `403804a7…`,
token `98047b0b…`, zero `276e1164…`). So the labels describe the shipped program byte for byte, and the build stops
if a hash differs. **Coverage: 5,908,241 / 5,908,241 gates (100 %)** have a source op. 344,481 of them (5.8 %) are
output elements with a tensor index; the others are internal to their op, mostly the arithmetic circuits, and carry
the op and circuit name ([provenance_inline.json](results/reglu_lens/provenance_inline.json)). The sidecar is 0.5 MB,
in `build/`.

Every gate gets one of three **kinds**:

| kind | meaning | gates |
|---|---|---:|
| learned | reads trained weights: weight selection, QKV / O / FFN / cube / unembedding matmuls, norms with learned gains, embedding | 1,393,576 |
| model | the transformer's weight-free arithmetic: RoPE, attention scores, the integer softmax, value mixing, quantizers, residual adds | 2,964,795 |
| compiled | runtime: clock (argmax, priorities), actor controller, phase, cache addressing and writes, the skill, state muxes | 1,549,870 |

The softmax alone is 2,256,676 gates: the exp and probability-division circuits for every (head, key) pair of the
160-slot cache.

**There is no `block2.*` gate.** The four blocks run on the same gates: the phase one-hot selects the block's weights
and its cache bank. A gate's layer is therefore a property of the microtick (phase 1–4 is blocks 1–4), not of the gate.
The tools label a wire with (source op, element) and a microtick with its phase.

## 2. Traces and interventions

- `LensNetwork`: the packed program evaluated by `reglu_lens.c`. It is the same checked int64 kernel as
  `packed_reglu_cpu.c`, except that it keeps all 6.09M wires and applies patches `{tick: [(wire, value)]}`. A patch
  overrides the wire right after it is written, whether a constant, a state input or a gate output, so every reader
  sees it. A `Run` on it equals the packed executor's run exactly: final state and records are tested.
- `LensRun` records, per microtick, the **sparse diff of the feedback state** (281 changed scalars per tick on average
  in the case study) and the **changed wires per source op**. `flat_at(t)` and `bank_at(t)` recompute any tick's input
  or full wire bank exactly. Full wire diffs (`keep_wires=`) are opt-in per tick: a microtick changes 1.18M wires on
  average (20 %), so whole-run wire diffs would be about 4 GB. The state diffs plus recomputation are the compact exact
  record.
- `replay(net, flat, tick, patches)` restarts from any recorded tick. `feedback()` is the raw recurrence without the
  `Run` shell. Patching state input wires at tick t is the same as editing the state before t.
- Activation patching by source op: `gate_wires` / `component_nodes` / `element_wires` group wires with the
  provenance, and `patch_from(other_bank, wires)` copies their values from another run at the same tick.

Tested (`tests/test_reglu_lens.py`, on a small recurrent graph and on the trained archive):

- patch + replay from a recorded tick equals a fresh run with the same patch;
- an input-wire patch equals a fresh run whose state was edited;
- the lens run equals the packed run.

## 3. Exact attribution

`attribute(net, wire, stop=)` decomposes one wire of an evaluated bank into leaves: state inputs, constant cells (keyed
by the gate that reads them, so a learned weight is a leaf of the op that uses it), and the wires in `stop`. Every gate
is `v = L · ReLU(G)`, and the convention holds one factor at its value:

- `G ≤ 0`: `v = 0`, nothing passes.
- `G` reads only constants: hold `ReLU(G)`, pass through `L`.
- `L` reads only constants, or both sides change and `|L| ≤ 1` (a 0/1 selector times data): hold `L` and pass through
  `G`, which is linear because `G > 0`.
- otherwise (a product of two changing values, e.g. q·k): hold `ReLU(G)`, pass through `L`.

The coefficients are Python integers. The function **checks that Σ coefficient · value equals the wire's value** and
raises otherwise. The tests check this for every output of a random program on 12 states, and for a trained logit.
`aggregate(..., by='component' | 'kind' | 'element')` sums the parts by source op, by learned/model/compiled kind, or
by element. `through` gives the linearized amount crossing each op's outputs; it is not a partition across ops.

**Limit, stated plainly.** Through a step function (a comparison, a bit of a rounding shift or of a division circuit)
every path is held at a saturated ReLU, so the decomposition of a rounded quotient ends in constant cells. It is exact
but says nothing about the data. Attribute below the rounding instead: use `reduction_gates` to target a matmul's
integer accumulator (e.g. `acc[t] = Σ_d codes[d] · W[t,d]` of the unembedding), or pass a cut with `output_stops`.
Attributing a logit through the final norm's rounding is therefore not informative, and it is not claimed.

`boundary(net, prov)` lists, statically, every edge from a learned or model wire into a compiled gate.

## 4. Case study: the 0/60 out-of-range failure

For `nested(0 + 16, book A)` the root writes the child question `BOOK_A 0 + 4 QEND` instead of `… 16 …`
([ood_counterexample.json](results/actor_mid_cpu/ood_counterexample.json)). Clean run: `nested(0 + 12, A)`, same
length, which writes 12. The two runs agree at every position up to 13, apart from the operand at position 5. Position
13's token is chosen from the logits of position 12's forward: microticks 73 (begin) to 78 (finish). In the corrupted
run, logit(4) = 861,152, logit(16) = 277,248 and logit(12) = 120,964. Everything below ran on the shipped circuit.
Evidence: [case_study.json](results/reglu_lens/case_study.json).

**Survey (60/60).** In every out-of-range case the in-range operand is copied correctly. The out-of-range one (16–29)
is replaced by an in-range number, never by itself: 13 ×12, 0 ×10, 11 ×9, 8 ×8, 2 ×6, 3 ×5, 4 ×4, 14 ×4, 5, 7. The
replacement depends on the operand and the book (16 → 4 as second operand in book A, 16 → 3 as first operand); it is
not a fixed shift.

**Where the operand travels.**

1. *Cache entries.* Before position 12's forward, the K/V cache entries that differ between the runs are those at
   layer 0–3, positions 5–12. Patching each (layer, position) separately, only **block 2's entry at position 5** (the
   operand) changes the outcome. Clean → corrupted makes the root write 12 (logit(12) − logit(4) = +1,421,854; the
   clean run has +1,438,734). Corrupted → clean makes the clean run write 4. Every other single entry leaves the token
   unchanged in both directions.
2. *Keys or values.* At block 2 (tick 75), patching the cache read of **VT** (the 2-trit value levels) flips to 12.
   Patching **KT / KS** does not. The keys don't carry the operand, the values do.
3. *Attention.* At block 2 **all four heads put exactly 32768/32768 of their weight on position 5**, in both runs: the
   integer softmax gives an exact one-hot. The query finds the operand perfectly; what it reads is wrong.
4. *Heads.* Patching one head's output at block 2 from clean: head 0 alone restores 12, head 2 gives 15, head 1 gives
   0, head 3 does nothing. Noising any single head of the clean run does not flip it, so the copy is redundant across
   heads. No head output in blocks 1, 3 or 4 changes the token. The FFN of blocks 3–4 helps read the copied value
   out: patching block 3's FFN input narrows the gap (−740,188 → −377,557) but does not flip the token.
5. *Size of the copied value.* Exact residual decomposition (`x + attn` equals the residual sum at every block, with no
   clipping): block 2's attention output has L1 norm 25,956,930 in the clean run and 4,426,692 in the corrupted run.
6. *Transplants.* Block 2's K/V entry at position 5 taken from `nested(0 + b)` for every b in 0–30 and written into
   the corrupted run:
   - b = 0–15: **the root writes b in all 16 cases**;
   - b = 16–30: it writes an in-range number (b = 30 → 15; b = 16 itself → 4), never 16–30;
   - the V entries of operands 16–30 are small: L1 209k–459k, against 499k–742k for 0–15.

**Finding.** The operand is lost in **the value vector that block 2 caches for the operand position**. That vector is
computed from the embedding of a token that was never an operand in training, plus block 1's output. The loss is not in
attention (an exact one-hot onto the operand), not in the keys, and not in the compiled copy. Nothing from an in-range
run restores 16: in training no child question ever had an operand above 15 (chains reach 14), and no transplanted
entry from 0–30 makes the root write any token from 16 to 30. Patching from in-range runs localizes the failure. It
cannot repair it, and we found no single wire group that does.

**What the compiled side reads.** Exact attribution of the child's copied operand, token memory `t[21]` at its begin
tick, gives one leaf: **`state.t[13]` with coefficient 1** (value 27, the token "4"). The controller copies the token the
root wrote into token memory and reads no hidden state. Statically, the learned/model → compiled edges are only:

| learned / model op | compiled reader | edges |
|---|---|---:|
| embed | state.x (residual register) | 128 |
| ffn.cube (block output) | skill.inject (the residual the skill adds to) | 128 |
| kv.quant.K / V | cache.write.KT / VT, KS / VS | 640 / 640, 20 / 20 |
| unembed | state.logits (the logits register) | 85 |

So in-tick, no compiled decision (clock, controller, skill) reads a learned wire. Learned outputs reach them only
through registers: the logits register (argmax by the clock next tick), token memory, and the residual / cache state.
The exact unembedding accumulators at tick 78 decompose over the final norm's 128 codes: `acc[4]` = 99,763,
`acc[16]` = 25,259, `acc[12]` = 15,165. The parts sum exactly, and every leaf is learned.

**Honest scope.** One clean/corrupted pair, one operand slot, one seed. The survey covers all 60 cases but the
patching covers only this pair. The patching is single-group: interactions between groups are not explored. The
"value is small" observation is a correlation over 31 transplants, not a mechanism. Why block 1 and the embedding
give unseen operands small block-2 values is not analyzed.

## 5. Viewer

`build/reglu_lens/case/viewer.html` (static, self-contained; written by the case study) shows:

- the token strip by owner;
- a strip of changed wires per microtick (learned / model / compiled);
- a tick slider with the phase, position and changed source ops;
- the op-patching heat table for ticks 73–78;
- the head, cache and transplant tables;
- the attention to the operand, the attributions and the boundary.

It lives under `build/` and is not committed.

Gate-level analysis (the footprint of one token per microtick, minimal gate cuts, compiled decisions with tern
source lines): [reglu_gates.md](reglu_gates.md).

## 6. The leaf answer, end to end

A direct leaf `BOS BOOK a + b =` makes the model write `PUBLISH`. The forward of `PUBLISH` (position 6) gets the
skill's result after block 2: 31 one-hot wires `y` times the frozen 31×128 port `P` (±2^16), so `inject = P[a+b]`.
Blocks 3–4 then turn it into the label `BOOKS[book, a+b]`. We traced how, over **all 72 held-out leaves (36 operand
pairs × books A and B)**. Code: [tfs/reglu_lens2.py](../tfs/reglu_lens2.py) (`python -m tfs.reglu_lens2 leaf`,
~2.5 min). Evidence: [leaf_mechanism.json](results/reglu_lens/leaf_mechanism.json). Tests:
[tests/test_reglu_lens2.py](../tests/test_reglu_lens2.py).

**Method.** `Model.forward` recomputes one position's forward on the trained integers. It is the tensor program the
circuit was lowered from, and its logits equal `Decoder.forward_rows` and the circuit's logits register exactly
(tested). Every intermediate is a named *site* (the residual, per-head attention outputs, the FFN's 16 code projections
and its 64 pair activations, the skill's wires) that can be read or replaced. A replay of one forward takes about 3 ms;
a microtick of the 6.09M-wire bank takes about 28 ms. Patching is **resample patching**: a site takes its value from
another held-out leaf, the *donor*, usually the same operands with the other book, or another sum with the same book.
Each count below is exact (no sampling, no noise). The three decisive interventions were then re-run on the shipped
circuit, as state edits replayed through the six microticks of the `PUBLISH` forward. All 3 × 72 logit vectors equal
the tensor-level ones bit for bit.

**The mechanism.** Two paths that meet in block 4's FFN.

| claim (resample patching, 72 held-out leaves) | result |
|---|---|
| blocks 1–2 at `PUBLISH` (the residual before the skill) from **any** other held-out leaf | label kept **5112/5112** |
| the skill's injection from a leaf with another sum | writes the donor sum's label 70/72 |
| block 4's input residual `x3` from the **other book** (same operands) | own label **72/72** |
| `x3` from another sum, same book | donor sum's label **72/72** |
| block-4 K/V cache entries of `BOOK` (pos 1) and `+` (pos 3) from the other book | other book's label **72/72** (circuit: 72/72, logits equal) |
| all other block-3/4 cache entries of the prompt, jointly, from the other book | own label **72/72** |
| single entries: block-4 `BOOK` alone 65/72, every other single entry (blocks 3–4) | 0/72 |
| block-4 attention output (all heads) from the other book | other book 65/72 |
| block-4 heads: 3 alone / 0 alone / 0+3 / 1+2 | 27 / 0 / 56 / 0 |
| residual after block-4 attention (`x3 + attn4`) from the other book | other book **72/72** |
| FFN4's 7 code projections {0, 3, 4, 8, 9, 11, 12} from the other book | other book **72/72** |
| FFN4's other 9 codes, jointly, from the other book | own label **72/72** |
| result port +1 (the circuit's `intervention_delta`, on the circuit) | label of a+b+1, 72/72 (logits equal) |

1. *Sum path.* `y → P → inject → block 3 → x3`. The residual entering block 4 carries the sum and nothing about the
   book that the answer needs (row 3 and row 4). Block 3 refines it: its 16 FFN codes are 73–98 % explained by the sum
   (variance shares), and block 3's attention and FFN from another sum write that sum's label 60/72. Blocks 1–2 at
   `PUBLISH` are irrelevant: any other leaf's residual works (5112/5112). The skill's port carries the sum.
2. *Book path.* The `BOOK` token's own forward writes block 4's cache entry at position 1. Block 4's attention at
   `PUBLISH` reads it, with heads 0 and 3 putting about half their weight on it (15,641 and 14,124 of 32,768 on
   average; the rest mostly on `PUBLISH` itself). That entry, with the `+` entry at position 3 (a secondary carrier:
   65 → 72), decides the book. Every other prompt entry of blocks 3–4, swapped jointly from the other book, changes
   nothing.
3. *Combination.* FFN4 is bilinear: two 8-dim code vectors, the 64 pair products `x_i y_j`, and a 128×64 matrix.
   Seven of its 16 codes carry the book. They are 33–94 % explained by the book, and code 12 alone by 94 %. With those
   seven from the other book, the model writes the other book's label in 72/72 cases. The 64 pairs mix book codes with
   sum codes, and that product is the (sum, book) → label table.
4. *Readout.* The unembedding reads what FFN4 writes. We split the *book-separating margin* exactly: own label vs the
   other book's label for the same sum, over the 72 cases (positive in 72/72). The split is the linear part of each
   residual component through the final norm at the row's fixed scale, plus explicit rounding terms. The parts sum to
   the integer margin exactly (`Fraction`s). FFN4's pairs that touch a book code write **81.7 %** of it. The other
   FFN4 pairs write 6.5 %, FFN3 5.0 %, block-4 heads 0/2/3 1.9/1.5/1.3 %, the injection itself 0.3 %, and rounding
   0.01 %. Against the strongest other token instead, the margin is spread out (injection 22 %, FFN3 19 %, FFN4 book
   pairs 29 %): every label's score rests on the sum code, and FFN4 adds the book-specific part.

**Lookup or computation?** Computation, in block 4's FFN. The map cannot be a lookup in the unembedding. Suppose a
readout adds a sum part and a book part through one norm scale. Correct answers for both books then require
h(A(s)) > h(B(s)) for every sum, with h(t) the book preference of label t. That fails around any cycle of the
permutation B∘A⁻¹, and the two codebooks' permutation has cycles of length 8 and 21 (plus 2 fixed points). Measured:
zeroing FFN4's write leaves 53/72. The learned map itself: injecting every sum s into every held-out leaf gives
`BOOKS[book, s]` in **2159/2232** (96.7 %). Of the 73 misses, 68 are at the extreme sums 0–3 and 26–30, all in prompts
whose own operands give another sum (the 72 natural leaves are all right). Per-sum counts are in `sum_to_label`.

**Circuit (complete at this granularity).**

```text
y[0..30] ──P (frozen 31×128)──► inject ─► block 3 (attn + FFN: the sum code) ─► x3 ──┐
                                                                                     ├─► FFN4: 7 book codes × 9 sum codes
BOOK (pos 1), '+' (pos 3) ─► their block-4 K/V ─► block-4 heads 3, 0 ─► attn4 ──────┘      → 64 pairs → write (81.7 %)
                                                                                              ─► final norm ─► unembedding
not needed: blocks 1–2 at PUBLISH (5112/5112), all other prompt K/V of blocks 3–4 (72/72), heads 1, 2 of block 4 (72/72),
FFN4's 9 other codes as a book carrier (72/72)
```

**Scope.** One seed and one model. "Complete" is at the granularity of residual sites, heads, cache entries and FFN
codes, under resample patching from held-out leaves. Single FFN4 pairs are not separable: no single pair moves any case,
because the interaction is the bilinear form as a whole. Heads 0 and 3 together carry 56/72 of the book and all four
65/72; the rest rides on the residual `x3`, which carries no book information that matters on its own. Zero-ablation
is a harsher test, and the doc does not use it as evidence: zeroing 109 of block 3–4's 136 heads and pairs still
leaves 72/72, but the 27 left are not a clean set.

## 7. Cross-tick dataflow of a whole conversation

Between microticks the state is the only carrier, so a dependency across ticks is exactly a dependency on state
entries. Each position p's forward leaves three carriers:

- its token in **token memory** `t[p]`, read only by the compiled side (copies, the skill's tail, the controller);
- its **cache row** `C[p]` (K/V at all four blocks), read by later forwards of the same owner;
- the **logits register**, which the clock's argmax turns into `t[p+1]`.

`Conversation` patches one carrier alone and replays the shipped circuit exactly to the end of the run:

- `t[p]` := another token right after its begin tick. The forward has already embedded the original, so only
  token-memory readers see the edit. Numbers and labels go to the next one, markers to PAD.
- `C[p]` := 0, right after block 4 wrote it. For rows that matter, the same is done one block at a time.

An edge goes from a carrier to the first other position whose token changes. The compiled copies are also
decomposed by exact attribution (`tfs/reglu_lens.attribute`). Code: `dataflow` (`python -m tfs.reglu_lens2
dataflow --case nested,1,9,0`, 22 min on a loaded machine). Evidence:
[dataflow_nested_1_9_0.json](results/reglu_lens/dataflow_nested_1_9_0.json).

The conversation is the held-out `nested(1 + 9, book A)`: 52 tokens, 313 microticks, three actors. The root writes a
DELEGATE question, the child writes a leaf question, the grandchild publishes `label5`, and the answer is copied back
up twice. We tested 51 token-memory carriers, 50 cache rows and 44 single-block rows. **31 carriers change the root's
answer** (20 token-memory, 11 cache rows). This is the whole trace from the prompt to the answer:

```text
prompt  C[3] '1' ─block 2─► root writes t[11] '1' ─copy×1─► child t[19] ─C[19] block 2─► child writes t[26] ─copy×1─► grandchild t[33] ─┐
prompt  C[5] '9' ─block 2─► root writes t[13] '9' ─copy×1─► child t[21] ─C[21] block 2─► child writes t[28] ─copy×1─► grandchild t[35] ─┤ memory
prompt  C[1] NEST ─block 1─► root writes DELEGATE (9)      child C[18] BOOK ─block 1─► child writes t[25] ─copy×1─► grandchild t[32] ─┤ (the skill's tail)
                                                                                     grandchild C[32] BOOK ─block 4─────────────────────┤
                                                                                                                                         ▼
                 root answer t[50] ◄─C[47] block 1─ root t[47] ◄─copy×1─ child t[44] ◄─C[41] block 1─ child t[41] ◄─copy×1─ label t[38]
```

What the trace shows:

- **Actors meet only through token memory, and every crossing is a compiled copy with coefficient 1.** Exact
  attribution of each copied token gives a single leaf, `state.t[source]` with coefficient 1: 11 question tokens
  and 2 answers. The literal markers (RESULT, DONE) attribute to constant cells. Inside an actor, learned tokens
  read cache rows, never token memory: editing token memory at a learned or prompt position changes nothing unless
  a compiled reader picks it up.
- **The operand is read from block 2's cache row**, by the root and by the child alike. Zeroing that block alone
  changes the written operand; zeroing blocks 1, 3 or 4 does nothing. This is the cache bank that loses out-of-range
  operands (section 4).
- **The grandchild's skill reads its operands from token memory, not from the cache.** Editing `t[33]` or `t[35]`
  changes the label, while zeroing `C[33]` or `C[35]` does not. The book reaches the label through `C[32]` at
  block 4, which is section 6's mechanism, here inside a live conversation. The format tokens BOS, `+`, `=` and
  BOOK in its token memory also matter: the skill checks the question's shape.
- **Answers travel up by copy and by block 1.** The child's answer `t[44]` reads its copied result through `C[41]`
  at block 1, and so does the root's answer through `C[47]`.
- **Not carriers of the answer:** all 7 prompt token-memory slots (the root reads its prompt only through cache
  rows); every cache row of a forced copy except the operand, book and result rows above; the root's own question
  rows `C[8..14]`; and `C[2]`, the root's BOOK, whose single-row zeroing does not change the root's written BOOK
  (the book also reaches position 10 through other rows).

Scope: one conversation, one alternative per carrier, single-carrier edits (no pairs). Registers (`regs`, `ctx_*`)
were not patched; they are themselves functions of the tokens through the compiled controller. A zeroed cache row is
an off-distribution value: the edges say that the information is read there, not how much of it.

## 8. The number code and the 0/60 failure

Section 4 found the out-of-range operand lost in block 2's V cache entry at the operand position. Here that entry is
mapped for operands 0–30 in all 60 failing contexts. For each failing case `nested(a + b, book)`, the slot holding the
out-of-range number (exactly one per case, since a + b ≤ 30) takes every value k = 0..30 while the rest of the prompt
stays fixed. We record the block-2 V entry (levels × scales, 128 values), the residual entering block 2, and what the
root writes. All 1860 roots run on the tensor model, and their written operands match the circuit's survey for all 60
cases. Code: `number_geometry` (`python -m tfs.reglu_lens2 numbers`, ~75 s). Evidence:
[number_geometry.json](results/reglu_lens/number_geometry.json).

- **In range it is exact.** k = 0..15 is copied correctly in **960/960** (context, k) pairs. k = 16..30 is never
  copied as itself, in any context.
- **The code is three-dimensional and angular, not a number line.** Centered per context, the in-range entries span
  a **3-dimensional subspace**: the first three principal components explain 39.3 + 29.7 + 28.3 = **97.3 %** of
  their variance, and the next one 0.4 %. Within it, the 16 numbers sit on a shell at mean radius 66,417 from the
  context's centre, each in its own direction. Neighbouring numbers are not neighbours: PC1's rank correlation with
  k is 0.52. The mean cosine between k and k + d falls from 0.27 (d = 1) to −0.31 (d = 8–10) and rises to 0.46 at
  d = 15. The code is a lookup of 16 directions, and no linear readout separates them: a least-squares probe
  trained on the 960 in-range entries predicts only 5/60 failures.
- **Out-of-range entries are small and point at a neighbour.** Entries for 16–30 lie at mean radius 26,316, inside
  the shell (L1 305k vs 597k). Each is read as the in-range number whose direction is closest.
  - *Prediction.* The nearest in-range direction (cosine in the 3-PC subspace, fitted on 0..15 only) predicts the
    wrong operand in **53/60** failures. The best-guess baseline (always 13) gets 12/60.
  - *Other metrics, all reported.* Cosine in the full 128-dim space 44, L2 37, L1 39, L2 after block 2's output
    projection 41, L2 of the residual entering block 2 34.
  - *Misses.* The 7 misses include `0 + 16` itself: it writes 4, and the angle points at 0.
- **Causal check.** Move each failing entry onto the in-range shell along its own subspace direction, drop its other
  components, re-quantize it to cache levels, and let the root write. It writes the predicted neighbour in **57/60**
  cases, the same wrong operand as unpatched in 54/60, and an in-range number in 60/60. Magnitude alone is not the
  failure: restoring the norm keeps the wrong number. The direction decides which number, and the out-of-range tokens'
  directions are those of in-range numbers.
- **Consistency.** The collapse depends mostly on the operand and its slot, not on the context. 54/60 cases write
  their group's majority value: second-operand 17 → 8, 18 → 11, 19 → 13, 20 → 2; first-operand 16 → 3 (4/4). It is
  not a fixed shift, and 16 does not map to 4 consistently. As second operand, 16 gives 4, 0 and 5 in its three
  contexts; as first operand it gives 3.

- **No value of that entry repairs it.** In `0 + 16` we wrote 2,200 synthetic entries into the operand slot:
  directions on spheres of 0.5–2.5× the shell radius in the subspace, and random 128-dim entries, all re-quantized
  to cache levels. The root then writes one of 0..15 (2,197) or a malformed question (3), and **never 16–30**. The
  downstream copy's image is the trained 16 numbers. So an exact repair cannot be an edit of this entry, or of the
  embedding that feeds it. It would have to change the readout in blocks 2–4 at the writing position, which is
  retraining, not an edit, so no repair was attempted.

Scope: one seed, one cache entry. The code's origin is not analyzed (the embedding of tokens 16–30, which were never
operands, plus block 1). The geometric predictor was chosen among the seven reported, after looking.

## 9. A proved intervention

A K/V cache entry is part of the state, so the transplant of section 4 is a run of the same program from a patched
state. The per-tick STARK of [wire_stark.md](wire_stark.md) ("Per-tick proofs") proves it unchanged:

- `S_72` is the input state of microtick 73 (the begin of position 12's forward) in the failing run
  `nested(0 + 16, A)`.
- `S'_72` is `S_72` with block 2's V cache entry at the operand slot (`VT[1, 5]`, `VS[1, 5]`) copied from
  `nested(0 + 12, A)`'s `S_72`. The two states differ in exactly **108 values, all in that entry** (132 values, 24
  of them equal).
- Seven ticks from each start: the four blocks and the finish of position 12, then the begin of 13, which writes the
  root's operand token `t[13]`. Both sequences are the packed program's raw outputs (`proof_states`).

```sh
uv run python -c "from tfs import reglu_lens2 as L; print(L.proof_states('build/reglu_stark_lens'))"
cd build/reglu_stark_lens        # inline.rprog, leaf.states, chain.states from build/reglu_stark (wire_stark.md)
W=../../wire_stark/target/release/wire_stark
$W reglu-calibrate inline.rprog leaf.states chain.states unpatched.states patched.states --out lens.widths --slack 20
$W reglu-setup inline.rprog lens.widths --out lens.setup
WIRE_STARK_THREADS=6 $W reglu-prove inline.rprog lens.widths lens.setup patched.states --from 0 --to 7 --dir patchedp
$W reglu-verify inline.rprog lens.widths lens.setup patchedp/tick_000{0..6}.proof \
   --initial patched.states:0 --final patched.states:7
```

**Widths had to be recalibrated.** The widths of wire_stark.md were calibrated on the leaf and chain runs (H_w
`ee6c790d…`). They do not cover the nested run: recalibrating on leaf + chain + the unpatched sequence already
changes them (806,162 output checks instead of 809,551). The proofs use widths calibrated on leaf + chain + both
sequences here, H_w = `252198af90805748…` (0 failing gates in the bound analysis), with their own setup. The
program is unchanged: H = `b020ab375b0c631b…`.

**Results** ([proved_transplant.json](results/reglu_lens/proved_transplant.json); M4 Pro, 6 threads, shared):

| | patched S'_72 → S'_79 | unpatched S_72 → S_79 |
|---|---|---|
| start commitment | `cdbe259312abfc7f` | `6a407fef260b32fa` |
| end commitment | `96d38cc44dc1c5be` | `169e4a0772d1b92e` |
| root's operand `t[13]` in the proved end state | **`12`** | **`4`** |
| verify (7 proofs, 35,119,476 bytes) | ACCEPT, 3.0 s (46.8 s with the setup recomputed) | ACCEPT, 2.9 s |
| prove | 2,958 s (first two ticks 987 s and 558 s at load average ~70, then 281–284 s) | 1,986 s (283–285 s per tick) |

Rejected: the patched proofs from the unpatched start ("tick 0: its input state is not the previous state"), and the
patched proofs with the unpatched end state ("the final state is not the last proved state"). Each proved next state
equals the executor's step exactly; the prover checks it before proving.

**What is proved, precisely.** The verifier accepts this statement: *the program with hash H and widths H_w,
started from the state committed by root r(S'_72), runs seven ticks to the state committed by r(S'_79).* The final
state is given in full and bound by its root, and its `t[13]` is the token `12`. The unpatched proofs make the same
statement from r(S_72) to a state whose `t[13]` is `4`. S_72 and S'_72 differ only in that cache entry, which a
reader checks by comparing the two given start states (`proof_claim`).

**What is not proved.**
- That S_72 is the state the honest run of `nested(0 + 16)` reaches from its prompt. That would take the 72-tick
  prefix, about 5.7 h at 283 s per tick. Here it rests on the executor's run, as do the other ticks in this document.
- That the donor entry is the one `nested(0 + 12)` computes.
- Anything about other contexts.

The proof certifies the causal claim "this entry, in this state, decides the operand": the effect is a theorem about
the shipped program, not a property of a simulator.

## Gaps

- Attribution through rounding and division circuits ends in constants (above). Section 6 adds a rational "linear part
  + explicit rounding" decomposition at the tensor level, for the final norm and the attention / FFN rescales only.
- Cross-tick dependencies (section 7) come from single-carrier state patches, not from a gate-level attribution
  chained across ticks. Learned reads of a cache row are tested by zeroing it, so an edge says where information is
  read, not how much of it.
- Sections 6–8 use the tensor-level replay and check the decisive interventions on the circuit; the trained
  checkpoint they read is a local build product like the provenance sources.
- Provenance needs the PR #377–#381 build products to rebuild. They are local, not in git; the shipped archive alone
  gives no labels.
- The viewer is static and covers one run; it does not re-run interventions.
