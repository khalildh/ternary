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

## Gaps

- Attribution through rounding and division circuits ends in constants (above). A rational "linear part + rounding
  error" convention at the tensor level is not done.
- No cross-tick attribution: leaves stop at the state inputs of the tick. Chaining through the previous tick's outputs
  is possible with `bank_at` but not implemented.
- Provenance needs the PR #377–#381 build products to rebuild. They are local, not in git; the shipped archive alone
  gives no labels.
- The viewer is static and covers one run; it does not re-run interventions.
