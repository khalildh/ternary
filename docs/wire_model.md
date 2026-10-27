# The trained integer hybrid as exact wire nets

This page compiles pieces of the trained integer hybrid (`runs/next6/step_198400`: d768, 12 layers, 8 heads, F 80,
CQ 45, K / V and queries on 4 levels, YaRN RoPE, trit E, two-level head 243 × 729) into exact
[wire](wire.md) nets. A wire net is a ReGLU net whose weights are all -1, 0 or +1:

    wire = (Σ ±1 · left wires) · relu(Σ ±1 · gate wires)

Each net is checked bit for bit against the Python spec (`tern/intref_hybrid.py`, through its own decoder). Its
size is measured, and the whole 1024-token forward is extrapolated from the measured pieces.

| file | what |
|---|---|
| `examples/wire/wbig.tern` | compact circuits (one int per term) with a claimed interval on every wire and every left / gate sum; `bc_eval` (wire by wire, every claim checked) and `bc_run` (the layered net); sizes |
| `examples/wire/wgad.tern` | the gadgets: comparisons, clamps, min / max, products, division by a constant and by a runtime value, `rshr`, `rdiv`, `rdivs`, `isqrt`, `iexp`, digit splits |
| `examples/wire/wnet.tern` | the model's ops: `lin`, `quant`, `inorm`, `codes`, `pair`, `cube`, the FFN, RoPE, levels, softmax, one attention head, the block, the embeddings |
| `examples/wire/wmodel_run.tern` | builds and runs them on given inputs (`gadget`, `lin`, `ffn`, `block`, `model`), and prints sizes (`sizes`, `measure`) |
| `examples/wire/test_wgad.tern` | the gadgets against plain-tern transcriptions of `tern/intref.py`, every input of small ranges |
| `tests/test_wire_model.py` | everything against the Python spec: gadgets on edge cases and random inputs, then next6's real weights and activations |

```sh
uv run pytest -q tests/test_wire_model.py                     # 25 tests, ~20 s (compiled)
uv run python -m tern.compiler examples/wire/wmodel_run.tern -o wm
./wm sizes runs/next6/step_198400                             # gadget sizes
./wm measure runs/next6/step_198400 ROPE.npy 1024 4096        # every piece of next6, then the whole forward (~100 s, 3.4 GB)
```

`ROPE.npy` holds the spec's k and q RoPE tables, `np.stack([tk.ravel(), tq.ravel()])` of
`intref_hybrid.rope_tables(1024, 96, 1024, 4096)`. Everything here runs compiled. In the interpreter the gadget tests
take 4 minutes and the model pieces would take hours.

## How the circuits are built

**Affine forms.** A value is an `Aff`: integer coefficients on wires, a constant, and an interval. It costs
nothing until an operation uses it as its left or gate side. There, a coefficient k outside -1..1 on wire w becomes
a +1 on a scaled wire. The scaled wire is the constant cell k times relu(w - lo_w), one cached operation, plus the
constant k · lo_w. A constant term is a +1 on a constant cell. So every weight is a trit, with no ladders.

**Intervals are claims, and every run checks them.** Every wire, and every left and gate sum, has a claimed interval.
The builders compute it by interval arithmetic, or take a tighter one that a gadget proves. Examples of proved
intervals: "the remainder is in [0, d)", "|v| · R ≤ m · R ≤ 127 · 2^32", or a Lean theorem. The intervals do two
jobs:

- **Sizing.** A comparison that an interval decides is dropped, and a quotient has only the digits its interval
  needs.
- **Range safety.** Every value stays inside ±6 · 10^18. tern's ints (±6.08 · 10^18) and an int64 net never wrap.

`bc_eval` panics at the first wire whose value leaves its claim. Inputs outside their declared range are caught the
same way. A runtime division also has a check operation that asserts its quotient bound. Check operations are
evaluated but are not part of the net. So every run of every test is also a test of every bound the construction
relies on.

**The net.** `bc_run` groups the operations by depth into layers, `v[idx] = (Wl v) * relu(Wg v)` with sparse trit
matrices. Every test runs both evaluators and requires them to agree on every wire. Sizes count wires (inputs,
constant cells, operations), layers (the depth) and nonzero trits (the terms of all left and gate sums, that is, the
nonzeros of the trit matrices).

## Gadgets

All gadgets compute the spec's integers exactly, for every input in their stated range. A division works digit by
digit from the top, in radix 4. Each digit costs two layers:

1. the digit's 3 threshold bits [r ≥ t w] = relu(r - tw + 1) - relu(r - tw);
2. one operation for the digit times the divisor taken off the remainder, and one for the digit times its place
   value added to the quotient.

The remainder's form is materialized once it has more than 4 terms (`opt` 2,4; `WBIG_OPT` overrides it). The table's
sizes are at the model's shapes (`./wm sizes`).

| gadget | construction | bound it assumes (checked on every run) | ops | layers | nonzero trits |
|---|---|---|---:|---:|---:|
| `rshr(v, s)`, round half up | `floor((v + 2^(s-1)) / 2^s)`, digits of the quotient | v's interval: \|x g\| < 2^46 (a norm's x · g) | 127 | 34 | 651 |
| `clamp(rshr(v, 20), ±(2^20 - 1))` (q, k, v) | the clamp first, on v (floor is monotone): 21 bits of quotient instead of 35 | \|v\| < 2^55 | 87 | 25 | 437 |
| `satc`, a clamp | `x - relu(x - hi) + relu(lo - x)` | none | 2 | 1 | 6 |
| lin's row scale + rshr: `clamp(rshr(acc rshr(a e, 24), 16))` | rshr(a e, 24) from the **digits of a** (shared by all rows): with p_l e = H_l 2^24 + L_l it is Σ H_l d_l + floor((Σ L_l d_l + 2^23) / 2^24), a 2-digit quotient; then one product and the output's digits | quant's a ≤ (2^31 - 1) · 2^8 / 127; \|acc\| ≤ 127² · 768 | 301 | 78 | 1474 |
| `rdiv`, the softmax's `((e << 15) + (S >> 1)) // S` | runtime divisor: the multiples t 4^l S one op each, shared by all keys of a row | **Lean** `rdivp_le` (p ≤ 2^15) and `row_sum_bounds` (S ≥ iexp(0)) | 246 | 60 | 1369 |
| the same, interval bounds only | divisor max(S, 1), quotient up to 2^15 · iexp(0) | none | 460 | 94 | 2315 |
| `rdivs(x, 127)` (backward's rounding) | sign · floor((\|x\| + 63) / 127) | \|x\| < 2^50 | 182 | 50 | 948 |
| `isqrt`, a < 2^62 (a norm's `ms << 14`) | bit by bit, R = a - res², the scaled bits 2^(j+k+1) b_j one op each | none beyond a's interval | 594 | 68 | 3257 |
| `isqrt`, a < 2^55 (the codes' norm) | | | 494 | 61 | 2690 |
| `iexp(d)`, d ≤ 0 | -d clamped at 1408206; z = nd // LN2_S by digits, 2^z as a product of the digits' factors, Horner with 3 runtime products and `rshr`s, then rshr(y, z) as one runtime division by 2^(z+1) | **Lean** `iexp_eq_zero` (0 once -d ≥ 1408206 = 31 LN2_S); `ipoly_range` (recomputed by exhaustion: the Horner steps' exact ranges) | 592 | 142 | 2884 |
| `iexp`, the code's cutoff z > 40 | the same with z ≤ 40 | none | 596 | 142 | 2909 |
| softmax of 64 scores (\|S\| < 2^36) | max tree, iexp of S - max, sum, `rdiv` | Lean, as above | 51170 | 208 | 262076 |
| the same, interval bounds only | | | 59452 | 243 | 309190 |
| `quant` of 768 (o's input) | absmax, R = (127 << 32) // max(m, 1) (runtime division), q = sign(v) · rshr-like(\|v\| R, 32) | \|v\| R ≤ m R ≤ 127 · 2^32 (proved, claimed) | 25744 | 68 | 127085 |
| `codes`, 2 × 80, CQ 45 | as quant on -45..45; n = isqrt(Σ p² + 4295); ac = (m << 32) // (45 n) | ac ≤ 2^32 / 45 (m ≤ n) | 6450 | 97 | 30252 |
| `inorm` of 768 (layer 0's attention norm) | v = rshr(x g, 16); s from the thermometer [max\|x\| ≥ 2^(23+t)]; zx = rshr(x, s) as one runtime division by 2^s per element (dividend x + h + 2^24 · 2^s ≥ 0, quotient ≤ 2^25); Σ zx² // 768, isqrt, a = (m << 31) // (127 rms) | a ≤ √768 · max\|g\| · 2^8 / 127 · 5/4 (the Cfg proof's bound m / rms ≤ √D \|g\|, plus slack for the roundings) | 189487 | 199 | 1114958 |
| one attention head (DH 96, 4 levels) over 64 keys | scores rshr((nq · nk) sq sk isq, 23), nq · nk = Σ nq (nk + 4) - 4 Σ nq; softmax; O = clamp(rshr(Σ p sv nv, 11)) | Lean, plus `softmax_mass` (Σ p ≤ 2^15 + n/2) for O's digits | 83363 | 285 | 431742 |
| the same, interval bounds only | not buildable: p · s_v leaves int64 (below) | | — | — | — |

`tests/test_wire_model.py` checks each gadget against the spec's function (`R.rshr`, `B.satc`, `B.rdivs`,
`R.isqrt`, `R.iexp`, `H.quant`, `H.codes`, `RT.inorm`, the softmax of `H.probs`). The inputs are the edges (every
power of two ± 1, every multiple of the rounding point, the ranges' ends, the cutoffs 1408206 and 1862466, all-zero
and single-spike rows, every shift s = 0..7) plus random values. Each test asserts that its inputs lie in the
gadget's range. `test_wgad.tern` checks rshr, divisions, rdiv, isqrt and iexp against plain tern on every input of
small ranges (the constant division in radix 2, 4 and 8).

**What the Lean bounds changed.**

- **The softmax is the one place where they matter.** Without `rdivp_le` (p ≤ 2^15) and `row_sum_bounds`
  (S ≥ iexp(0)), interval arithmetic does not know e ≤ S. So the probability's division needs 23 digits instead of 8:
  460 against 246 operations per probability. The softmax over 64 keys grows by 16% in operations and 18% in nonzero
  trits.
- **Without them the attention head cannot be built at all.** p could then be as large as 2^45. Its product with a
  value scale s ≤ 2^18 leaves int64 (the `attn 0 64` gadget stops at an operation whose claimed value reaches
  2^63). With them, `softmax_mass` (Σ p ≤ 2^15 + n/2) bounds O's sum, so O's rounding has the digits of the row's
  mass rather than of n times the largest probability.
- **iexp's cutoff.** `iexp_eq_zero` (1408206 = 31 LN2_S) lets the input be clamped at 31 LN2_S. With the code's own
  cutoff (z > 40) the gadget is only 0.7% larger, because interval arithmetic already shows y < 2^30: every shift
  past 31 gives 0, so the shift's divisor is clamped at 2^31 either way.
- **`ipoly_range`.** The exact Horner ranges equal what interval arithmetic gives here, so they change nothing.

The bounds that saved the most digits are not Lean's but the construction's own:

- the clamp before the shift (21 quotient bits for q / k / v instead of 35);
- the digit split of a shared unit (a lin row's scale: a 2-digit quotient instead of 18);
- "|v| R ≤ 127 · 2^32" in the quantizers;
- the per-row bounds that the actual weights and row scales give.

## Exactness on next6

Layer 0's activations come from the spec's own decoder (`intref_hybrid_decode.Decoder`). It runs on a 1-layer copy
of the checkpoint, holding the embedding rows of the window, over 8 tokens of `data/next-pile/valid.bin`
(offset 4096). `H.lin` and `H.cube` are wrapped to record their inputs and outputs.

| piece (default `opt` 2,4) | inputs | check | wires | ops | layers | nonzero trits |
|---|---|---|---:|---:|---:|---:|
| **2.** layer 0's `o` (768 × 768) with the residual: `satc(x + lin(o8, a_o, W8, e, 16, 2^31 - 1))` | o8, a_o, x of 8 positions | the 768 outputs equal, at all 8 | 162,004 | 147,620 | 82 | 1,164,690 |
| **3.** layer 0's triadic FFN, one token: inorm → xy (160 × 768) → codes → 6400 pair products → cube (768 × 6400) → residual | xm of 8 positions, one at a time | the 768 outputs equal, at all 8 | 464,180 | 408,696 | 507 | 6,992,062 |
| **4a.** layer 0, the whole block for the last of 8 positions: 8 norms, k and v of all 8 (q of the last), YaRN RoPE, K / V / query levels, 8 heads over 8 keys, quant, o + residual, FFN | the 8 embedding rows (6144 inputs) | equal to the decoder's residual stream after layer 0 | 5,089,992 | 4,820,089 | 1,196 | 37,952,107 |
| **4b.** a whole d32 2-layer model with next6's features (trit E, two-level head 9 × 9, 4 levels, CQ 45, YaRN), 3 steps of the spec's trainer | 8 token ids | every position's 81 logits and 9 group logits equal the decoder's, on 5 windows | 1,068,288 | 1,026,494 | 2,167 | 5,146,889 |

`o`'s 768 × 768 W8 has 435,516 nonzero weights; its net has 1.16M nonzero trits. Each nonzero weight is one trit:
the inputs of one row with the same |W8| = v ≥ 2 are summed with ±1 trits, and the sum is multiplied by v once (the
constant cell v times relu(sum + B)), plus ~3 trits per distinct |W8| of the row (about 23). The remaining ~880
trits per row are the row's rescale. The cube is the same: its 4.72M nonzero weights sit in a 7.0M-trit FFN, which
also holds the norm (1.1M) and the xy projection. The block for 8 positions peaks at 3.0 GB in the builder, which is about the limit
here.

## Every piece of next6, and the whole forward

`./wm measure` builds each piece with each layer's own weights and counts it. The pieces are:

- per layer and token: the attention input (norm, q k v, RoPE at position 1023, levels), the attention output
  (quant, o, residual) and the FFN;
- one attention head over 1 to 128 keys;
- the final norm, the head (all 177,147 rows of E, in 44 chunks) and the group scorer (243 rows);
- the embedding of one token. E is trit, so the embedding is a one-hot of the token id over 177,147 values, then one
  ±1 sum per dimension over E's column.

Layer 0 (layers 1-11 are within 18%):

| piece | ops | layers | nonzero trits |
|---|---:|---:|---:|
| attention input: norm, q k v (2304 × 768), RoPE, levels | 678,460 | 312 | 4,841,611 |
| attention output: quant, o, residual | 173,364 | 132 | 1,291,775 |
| FFN | 408,696 | 507 | 6,992,062 |
| one head, one query: 1 / 8 / 64 / 128 keys | 11,012 / 19,050 / 83,363 / 156,712 | 193 / 277 / 285 / 286 | 56,499 / 97,940 / 431,742 / 814,156 |
| **per key per head** (64 → 128) | **1,146** | | **5,975** |
| head: final norm, 177,147 rows of E (95.4M nonzero weights), group scorer | 25.7M | 269 | 222.6M |
| embedding of one token (trit E) | 0.92M | 5 | 97.8M |

**The whole forward, T = 1024** (every position's logits). The terms are:

- per token: the embedding, the 12 layers' per-token pieces, the head;
- per layer, head and query position i: the attention of one query over i + 1 keys (the measured table up to 128
  keys, linear past it);
- 12 × 8 × 524,800 query-key pairs in all.

| | operations | nonzero trits |
|---|---:|---:|
| embedding | 0.94 · 10^9 | 1.00 · 10^11 |
| layers, per token (norms, q k v, o, FFN) | 1.66 · 10^10 | 1.72 · 10^11 |
| head and group scorer | 2.63 · 10^10 | 2.28 · 10^11 |
| attention (scores, iexp, softmax, values) | 5.87 · 10^10 | 3.06 · 10^11 |
| **total** | **1.03 · 10^11** | **8.1 · 10^11** |

That is 1.1 · 10^11 wires, counting 8.4 · 10^9 constant cells; that count is an upper bound, since the pieces' constants
are summed, not shared.

The depth is **about 15,300 layers**. This is the sum of the chain's pieces: per layer about 1,250 layers (attention
input 312, the 1024-key head about 300, output 132, FFN 507), times 12, plus the embedding and the head. It is an
upper bound, because parallel branches overlap. The measured block for 8 positions has 1,196 layers, against 1,228
from summing its pieces.

The radix and the materialization trade layers against trits (the whole forward at T = 1024):

| `opt` (radix bits, materialize past) | operations | layers | nonzero trits |
|---|---:|---:|---:|
| 2,24 (forms of up to 24 terms) | 1.29 · 10^11 | 11,587 | 9.9 · 10^11 |
| **2,4** (default) | 1.03 · 10^11 | 15,309 | 8.1 · 10^11 |
| 2,2 | 1.05 · 10^11 | 16,821 | 7.6 · 10^11 |
| 3,4 (radix 8) | 1.01 · 10^11 | 14,040 | 11.3 · 10^11 |

**Against the earlier estimate:**

- **"Linear layers with int8 weights cost about 5 trits per weight."** Measured: 1 trit per nonzero weight, plus the
  per-row rescale (a 768 × 768 lin: 2.7 trits per nonzero weight in all; the 768 × 6400 cube: about 1.2). The rescale
  `rshr(a e, 24)` takes a 2-digit quotient once a's digits are shared. The output's `rshr` + clamp is the bulk of a
  row's overhead: 16 digits for a 32-bit result.
- **"Runtime × runtime products cost a w_mul each."** One operation when one side's sign is known, as for a
  quantizer's |v| · R, acc · mult, p · s_v and a score's q · k terms. Two operations otherwise. The 6400 pair
  products take one operation each plus one per x_i: x_i relu(y_j + 45) - 45 x_i.
- **"rshr, scale multiplies, exact division, isqrt and iexp need deep bit-serial gadgets."** Yes. They are the depth:
  34 layers for a 30-bit rshr, 68 for isqrt of a 62-bit value, 142 for iexp, 199 for a norm, 507 for the FFN. They
  are also most of the trits outside the weights: about 6,000 per query-key pair per head in the attention, about
  710 per head row on top of its ~540 weights.
- **"A whole 1024-token forward would be ~10^10–10^11 units and tens of thousands of layers deep."** Measured:
  1.0 · 10^11 operations and 8 · 10^11 nonzero trits, about 15,000 layers deep. The attention's T² part is 57% of
  the operations and 38% of the trits. The head, 177,147 rows each with its own exact rescale, and the trit
  embedding together are 40% of the trits.

## Limits

- **Only the pieces were built.** The whole next6 forward is extrapolated from them. The largest net built and run
  is the 8-position block, at 38M trits and 3 GB. At this builder's ~60 bytes per term, a whole 1024-token net would
  need ~50 TB. Built layer by layer and streamed, it would be ~10^12 trit reads per forward.
- **The pieces' inputs are typed by their full ranges** (the residual stream ±(2^31 - 1), q8 ±127), not by the data,
  so the nets are exact for every input the spec admits. Tighter, data-dependent ranges would not be proofs.
- **The `inorm` unit bound.** The bound on a is the paper proof's √D |g| with 25% slack, not a Lean theorem. It is
  checked on every run (the division's check operation), not proved for every input.
- **Not built:** the training step (backward, the trit update) and block diffusion's masks. They use the same
  gadgets (the backward's `rdivs`, `satc`, the error quantizers' stochastic rounding from a PRNG input).
