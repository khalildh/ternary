# A grown ternary output tree for a byte-level model

Can the output of a byte-level language model be a **tree of 3-way (trit) choices** instead of a
256-way softmax, with the tree **grown during training from the model's own output vectors**? The
idea comes from the "neurons are poles / coarse-to-fine" picture of Goodfire's essay *Neural Networks
Are Already Clean* (Cammarata, Oct 2026): if the output directions of a trained model organize
themselves along a few axes, the coarse decision at the root of the tree should be a cut along the
top axis of the output vectors (its two poles and the middle), and so on down to single bytes. Code:
`examples/trit_tree/tree_lm.tern` (tern, compiled; float32 on one CPU core); results:
`examples/trit_tree/results.json`.

**Short answer.** Every tree costs about **0.1 bits per byte** against the flat softmax (2.30–2.33 vs
2.197), **whatever the grouping**: the fixed 6-trit code, a tree grown along byte value, and a tree
grown along the pole axes of the output vectors all end within 0.03 of each other (1 seed). So the
pole grouping is no better than byte-value order here. Growing the tree does shorten the paths from 6
choices per byte to 3.6 at no cost in accuracy, and the split machinery is nearly function-preserving
(the first split costs 0.1–0.2 bits per byte, later ones < 0.01). Nodes restricted to a single
direction (logits −v·h, b, +v·h: one dot product and two thresholds per node) are too restrictive:
+0.6 bits per byte. The follow-up on a token model in JAX,
[Ternary code output heads](byte_level.md#ternary-code-output-heads-token-model) in docs/byte_level.md
reaches the same conclusion from the other side:
fixed codes lose, learned trit codes work, and a latent-free trit output head costs about 0.03 bits per byte against a float table (trained from scratch; converting a trained model's table after the fact does not work).

## Setup

**Model.** The previous K = 10 bytes → a 24-wide embedding each → two tanh layers of width 384 → h.
The output is a tree of softmax nodes over one slot table W_t (rows of 384 weights plus a bias in the
last column): every node is a softmax over its children, each child one row of W_t, and
p(byte) is the product of the choices on its path (hierarchical softmax). 345 K parameters in use for
`flat` (the slot table is allocated for 2048 rows; a ternary tree uses about 380).

| variant | output tree | choices per byte |
|---|---|---|
| `flat` | one 256-way softmax (the target) | 1 |
| `fixed` | the 6-trit balanced-ternary code of b − 128, most significant trit first, as a tree; single-child chains collapsed (128 nodes) | 6.0 |
| `grow_pole` | start flat; after 20% of the steps, every 2% of the steps each node with more than 3 children splits into 3 along the **top principal direction of its children's output rows** (− pole, middle, + pole), cut into thirds of training byte frequency; until every node is a 3-way choice | 3.62 |
| `grow_value` | the same schedule, cut along **byte value** (the control) | 3.65 |
| `grow_pole1` | `grow_pole` with **single-direction nodes**: children ordered (− pole, middle, + pole), logits (−v·h + b₀, b₁, v·h + b₂); the rows are projected onto that form after every optimizer step, and the 2–3-child nodes left at the end of the growth are converted to it | 3.63 |

"Choices per byte" is the frequency-weighted expected path length on the training bytes; with
3-way nodes the information-theoretic floor for 256 symbols is log₃ 256 = 5.05 choices for a
balanced tree, and 3.6 is possible because frequent bytes get short paths (the cut by frequency is
a Huffman-like layout).

**A split.** The node's children are sorted (by the projection of their rows onto the top principal
direction of the rows, found by 60 power iterations, or by byte value) and cut into three nonempty
groups of about equal byte frequency. A group of one child keeps its row; a group of several becomes
a new node whose children keep their rows (so p(child | group) is unchanged), and whose own row in
the parent is initialized to the mean of its members' rows plus log(size) on the bias (the Jensen
bound), then **fitted**: 300 Adam steps on 4096 pooled training positions whose next byte lies under
the node, with cross-entropy against the old p(group | node) = the sum of its members' old
probabilities. Only the split node's own three slot rows move (the rows below it are untouched), so a
split changes the model's distribution only by the fit's residual. In a 2000-step check run (growth from step 401, a round every 40 steps) the first
split cost 0.09 bits per byte (3.346 → 3.438), the mean-row initialization alone cost 0.57 on the
same split and 3.1 on a value split, later splits cost < 0.01, and the tree was fully ternary at step
921 (159 nodes, 3.58 choices per byte, 14 rounds) with 2.718 held-out bits per byte at step 2000.

**Training.** Adam, lr 2e-3 with a 200-step warmup and cosine decay to 5%, batch 256, 8000 steps
(2.05 M training positions), float32, seed 0 only. Corpus: the ~10 MB repo-text corpus of
docs/byte_level.md (`bytelevel/local_corpus.py`: the repo's tracked `.md`/`.txt` files plus
`/usr/share/doc` text; 9.6 M training bytes after the 95/5 split, the last 5% held out). Held-out
bits per byte on 16384 evenly spaced positions; the before/after numbers around a split on 4096.
One run is one CPU core (tern compiled for Linux x86-64), 1.5–2.2 h each.

## Results

Held-out bits per byte (lower is better), seed 0:

| variant | step 2000 | 4000 | 6000 | **8000** | vs `flat` | choices / byte | nodes | time |
|---|---|---|---|---|---|---|---|---|
| `flat` | 2.592 | 2.376 | 2.235 | **2.197** | | 1 | 1 | 1 h 52 |
| `fixed` | 2.746 | 2.524 | 2.366 | **2.308** | +0.11 | 6.00 | 128 | 1 h 31 |
| `grow_value` | 2.872 | 2.506 | 2.351 | **2.300** | +0.10 | 3.65 | 151 | 1 h 57 |
| `grow_pole` | 2.905 | 2.535 | 2.388 | **2.326** | +0.13 | 3.62 | 155 | 2 h 10 |
| `grow_pole1` | 3.284 | 3.137 | 2.984 | **2.942** | +0.75 | 3.63 | 146 | 1 h 56 |

All three multi-way trees are within 0.03 of each other and 0.10–0.13 behind the flat softmax; the
grown trees start their growth 0.2 behind the fixed tree at step 2000 and have caught up by step
4000. The flat and grown runs share the first 1600 steps exactly (same seed, same batches), so the
split rounds below start from the same model.

### Growth, round by round

Every 160 steps from step 1601, each node with more than 3 children splits. `max children` is the
widest node below the root (the growth stops when it is ≤ 3); the before / after numbers are on 4096
held-out positions.

`grow_pole` (74 splits, 14 rounds):

| step | splits | nodes | choices / byte | max children | bpb before → after | Δ |
|---|---|---|---|---|---|---|
| 1601 | 1 | 4 | 2.00 | 235 | 2.655 → 2.863 | +0.208 |
| 1761 | 3 | 13 | 3.00 | 207 | 2.747 → 2.825 | +0.078 |
| 1921 | 4 | 25 | 3.43 | 184 | 2.818 → 2.839 | +0.021 |
| 2081 | 5 | 38 | 3.56 | 170 | 2.799 → 2.814 | +0.015 |
| 2241 | 10 | 53 | 3.62 | 160 | 2.765 → 2.768 | +0.002 |
| 2401 | 3 | 60 | 3.62 | 126 | 2.771 → 2.771 | 0.000 |
| 2561 | 4 | 70 | 3.62 | 119 | 2.711 → 2.711 | 0.000 |
| 2721 | 6 | 81 | 3.62 | 107 | 2.716 → 2.715 | −0.001 |
| 2881 | 4 | 89 | 3.62 | 63 | 2.661 → 2.661 | 0.000 |
| 3041 | 4 | 97 | 3.62 | 32 | 2.636 → 2.636 | 0.000 |
| 3201 | 5 | 109 | 3.62 | 27 | 2.620 → 2.620 | 0.000 |
| 3361 | 7 | 125 | 3.62 | 12 | 2.585 → 2.585 | 0.000 |
| 3521 | 10 | 145 | 3.62 | 5 | 2.535 → 2.535 | 0.000 |
| 3681 | 8 | 155 | 3.62 | 3 | 2.576 → 2.576 | 0.000 |

`grow_value` (78 splits, 13 rounds): +0.129 (2.655 → 2.784), +0.101, +0.033, +0.007, +0.003, then
≤ 0.001 per round; fully ternary at step 3521 (151 nodes, 3.65 choices per byte).

`grow_pole1` (72 splits, 14 rounds): +0.407 (2.655 → 3.062), +0.327, +0.114, +0.055, +0.011, then
≈ 0; fully ternary at step 3681 (146 nodes), and the conversion of the remaining 74 multi-way nodes
to single-direction form at the same step cost another +0.115 (3.063 → 3.178).

The first splits are the expensive ones in every run (the root and its three children carry most of
the choice), and the cost grows with how much the new node form restricts the old one: a value cut
of the root costs 0.13, a pole cut 0.21, a pole cut with single-direction rows 0.41. Once the nodes
are small the fit is exact to the fourth decimal. Summed over the rounds, growth cost 0.27
(`grow_value`), 0.32 (`grow_pole`) and 0.91 + 0.12 (`grow_pole1`) bits per byte, of which the first
two are recovered by step 4000 and the third never is.

### What the pole tree learned

The root of `grow_pole` (bytes under each child; `<32>` is the space, `<10>` the newline):

| child | bytes |
|---|---|
| − pole | `<32> - . _ d e s t` |
| middle | `<10> ) , : a c f l n o p r u` |
| + pole | everything else (the 235 rare bytes: control, digits, capitals, `b g h i j k m q v w x y z`, …) |

and its children's children: {`<32> - .`}, {`_ d s`}, {`e t`}; {`<10> ) , : c p u`}, {`l n r`},
{`a f o`}; {`/ 0 1 2 3 A C S T b g k`}, {`( 4 5 6 7 8 9 B E L `` h i m v x`}, the rest. The top axis
of the output rows separates word-ending bytes (space, punctuation that follows a word, `d e s t`:
the common English suffix letters) from word-continuing ones (vowels and `l n r`, with the newline
and the closing punctuation `) , :`), with everything rare in the third group. That is a sensible
coarse decision, and the check run's root was similar (`<32> a d e s t` / `- . c i l n o p r u v` /
rest), so it is stable across runs. `grow_value`'s root is the value cut `0..':'` / `';'..'i'` /
`'j'..255`, which puts the space and newline with the digits and the letters in two arbitrary
halves. The `fixed` tree's root is the leading trit, {0..6} / {7..249} / {250..255}: a wasted
choice (p ≈ 1 for the middle) on every byte, and the reason it needs 6 choices for everything.

Prediction does not care: the pole tree is 0.026 **worse** than the value tree at the end, within
what one seed can resolve (the fixed / value / pole spread is 0.03 and the curves cross), and both
are 0.1 behind the flat softmax.

## Conclusions

- **A tree of softmax choices costs ~0.1 bits per byte against a flat softmax, whatever the
  grouping.** Fixed code, value order and pole order land at 2.31 / 2.30 / 2.33 against 2.20. The
  grouping that the "poles" picture suggests is no better than byte-value order (1 seed; the
  differences are within seed noise).
- **Growing works as mechanics**: the splits keep p(child | node) exactly and fit the new rows to the
  old group probabilities, so after the first two rounds a split changes the held-out loss by less
  than 0.001, and the growth takes the tree from 1 choice per byte to a fully ternary tree of 3.6
  choices per byte (vs 6 for the fixed code) in ~2000 steps without changing the final accuracy
  (2.30 / 2.33 vs 2.31). The first split (the root) is the expensive one, 0.1–0.2 bits per byte.
- **Single-direction nodes are too restrictive.** Forcing every node's three logits onto one
  direction (−v·h, b, +v·h) costs 0.6 bits per byte over free rows, and the conversion alone costs
  0.12 at the end of growth. One dot product and two thresholds per node is the form a trit decoder
  would want, but the children of a pole split are not ordered on one axis in h well enough for it.
- **Where the 0.1 likely comes from.** Hierarchical softmax puts a linear bottleneck on every group
  decision: the log-odds of a group given h are linear in h, whereas a flat softmax's log-odds of a
  group are a log-sum-exp of its members', which is not. And a deep row only gets gradient from the
  positions whose next byte lies under its node (the gradient to deep rows is sparse), while a flat
  row gets a gradient from every position. Both effects are independent of the
  grouping, which matches the result that the grouping does not matter.
- **Follow-up, elsewhere.** The question "can the output be trits" moved to a token model in JAX
  (docs/byte_level.md, *Ternary code output heads*): a **fixed** trit code (Golay or random) loses
  0.9 bits per byte at rank 45, a **learned** trit code (`ternlr`, BitNet-style) loses 0.08 at rank 45
  and beats the tied float table at full rank, and the **latent-free** trit head (`ternlf`) matches a
  float head of the same shape (1.803 vs 1.800). The trit output that works is a learned ternary
  matrix in a single softmax head, not a tree of sequential choices.
- **Speed.** tern's float path ran at about 0.6 GFLOP/s here (one core, 8000 steps of 0.52 GFLOP in
  6727 s for `flat`) against ~30 GFLOP/s for JAX on the same kind of core, ~50× per FLOP, which is
  why the further rounds moved to JAX. The tern program's value was the exact growth machinery:
  the slot table with per-node row lists, the batched head over a tree of any shape (`build_tables`),
  the function-preserving split and the fit, which are a few hundred lines of tern.

## Reproduce

```sh
uv run python -m bytelevel.local_corpus corpus.txt             # the ~10 MB repo-text corpus
uv run python -m tern.compiler examples/trit_tree/tree_lm.tern  # -> examples/trit_tree/tree_lm
for v in flat fixed grow_pole grow_value grow_pole1; do
  examples/trit_tree/tree_lm $v corpus.txt 8000 0 > tt_${v}_s0.txt
done
```

`tree_lm VARIANT DATA STEPS [SEED]` prints JSON lines: the configuration, `train_bpb` every 500
steps and `val_bpb` every 2000, one `"split"` line per growth round (`nodes`, `depth` = choices per
byte, `C` = the widest node below the root, `val_bpb_before` / `val_bpb_after`), a `"converted"`
line for `grow_pole1`, and at the end the bytes under the root's children and grandchildren. The
growth schedule is `STEPS / 5` steps flat, then a round every `STEPS / 50` steps; the check run
above was `grow_pole corpus.txt 2000 0`. `DATA` is any text file. Each run took 1.5–2.2 h on one
CPU core (Linux x86-64; `perl -e 'alarm 9000; exec @ARGV'` caps it).
