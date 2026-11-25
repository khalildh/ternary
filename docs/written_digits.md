# Written digits: MNIST with written rules, learned nets read back, and looped cell rules

**Question.** How far do hand-written rules get on MNIST, and can learned ternary nets be read back as tern and
compared with them? Every net here has trit weights and integer values, so it is a wire circuit (each unit
`(trits . wires) * relu(trits . wires)`, [wire.md](wire.md)) and the decompiler ([wire_decompile.md](wire_decompile.md))
turns it into a tern program that is checked equal to the net on every MNIST image (all 70,000).

**Answer, in short.**

- A written rule over exact features (holes by flood fill, skeleton endpoints, row profiles) reached **78.9%** on the
  test set after revisions on training errors (T1); written blind it got 56.7% (T0).
- A trit MLP on the pixels (integer backprop, the trit update) reaches **97.0%** (256 hidden units) and **95.6%**
  (64). It decompiles exactly, but long: the 64-unit net is 66 lines and 60,596 operators, the pixel sums of its units.
- A looped MLP (one shared block on a 32-trit state) does not gain from more passes on MNIST: its state settles
  after one or two. A **looped per-pixel cell rule** does: 17 trits learn the flood fill, accuracy rises with every
  pass until the fill completes, the rule decompiles to one line checked on all 64 of its inputs, and its hole cells
  equal the written flood fill's on all 70,000 images.

Splits everywhere: train[:50000] for training (and for looking at errors), train[50000:] for validation (also used to
compare thresholds in T1, so it is not clean for T1), the test set read once per model when it was frozen.
Data: `data/mnist/*-ubyte` (the idx files, unpacked; git-ignored). Programs run from the repository root.

## Written rules (`examples/wire/digits.tern`, `digits_lib.tern`)

Features, exact: binarize at 128, a 30 x 30 grid with a background ring; the background reachable from the border
(4-connected flood fill; holes are the rest, at least 2 pixels); a Zhang-Suen skeleton and its endpoints (pixels with
one skeleton neighbour); per-row left / right edges and runs; band statistics.

| rule | how it was made | train[:20000] | validation | test |
|---|---|---|---|---|
| T0 | written from what digits look like, no data | 54.2% (train[:10000]) | | **56.7%** |
| T1 | revised by looking at misclassified training images, no fitting | 79.2% | 80.9% | **78.9%** |

T1 per class on test: 1 96%, 0 88%, 8 86%, 6 80%, 7 79%, 4 77%, 3 74%, 9 72%, 5 66%, 2 65%. The largest confusions
are loopy 2s read as 3 (184), 3s as 7 (151), hooked 7s as 3 (102) and open 5s as 7 (99). Each further revision gained
under 1%, which is where it stopped.

## Learned nets, decompiled

The decompiler gained a **data domain** for this (`dc_opts_points`): a unit is decided on given points (the 70,000
images' inputs) instead of the box of the declared input ranges, which is astronomically large here; the code is
then claimed equal to the net on those points and checked there (`dc_lift_check`). Two more changes made pixel nets
readable: a relu over more than 16 inputs keeps its own sign (the canonical `relu(-g) = relu(g) - g` copied g's pixel
sum into every reader) and is rendered once, and a sum over more than 16 inputs read twice or more is a `let`. Atoms'
input sets were a 63-bit mask; with more inputs they are "many" and the two steps that need them are skipped.

**On the written features** (`digits_net.tern`: 18 features, a trit ReGLU net, coordinate descent with a cost per
nonzero weight): an 8-unit net of 75 weights reached 56% on validation and decompiles to 2 lines; larger nets stalled
near 59% on their training images. Coordinate descent on the trits is too weak for this; a gradient trainer was not
tried on the features.

**On the pixels** (`digits_pix.tern`: 784 -> H -> 10, the centered ReLU `relu(H p - rowsum(p))` with `p = x W1`, the
hinge loss, integer straight-through backprop, `trit_update`): the net becomes a wire circuit with no loss (the
centering is affine; integer coefficients are wire's ladders, which the decompiler folds back).

| hidden units | steps | validation | test | decompiled (exact on 70,000 / 70,000 images) |
|---|---|---|---|---|
| 8 | 4,000 | 85.8% | | 10 lines, 6,886 operators |
| 16 | 4,000 | 90.5% | | 18 lines, 14,785 operators |
| 32 | 4,000 | 94.7% | | |
| 64 | 2,000 | 95.9% | **95.6%** | 66 lines, 60,596 operators (before the two rendering changes: 1 line, 1,055,506) |
| 256 | 20,000 | 97.1% | **97.0%** | |

The 64-unit program is the net's own structure: 64 `let`s, each a +-1 sum over about 470 pixels, their total, and
each class score a signed sum of `max(64 * v_k - total, 0)`. Exact, but its content is about 30,000 pixel references
that mean nothing one by one; a unit costs about 900 operators at every size.

## Loops

**A looped MLP** (`digits_loop.tern`): an encoder reads the pixels once into 32 trits e; one shared block updates a
32-trit state, `h <- clamp(K h + relu(h Wh + e We2) Wo, -1, 1)` from `h = e`; a trit readout. Without the K term the
block's update swamped the +-1 state and every image fell into one fixed point after two passes (chance accuracy).

| net (D = 32 state trits, M = 64) | 4,000 steps | 20,000 steps |
|---|---|---|
| 1 pass | 91.3% | 91.9% |
| 4 passes, K = 16 | 88.9% | 88.2% |

By pass (K = 16, 4,000 steps): 63.4% after 0 passes, 88.6% after 1, 89.1% after 2, then flat. MNIST's classification
needs no sequential steps (every unit sees the whole digit through e on the first pass), the state settles and then
every later pass is identical, and the 32-trit state, not depth, is the bottleneck. The step decompiles once, not
unrolled: 65 lines, 7,336 operators, equal to the block on all 105,220 distinct (h, e) the net visits on the 70,000
images; by induction the loop equals the net on every image.

**A looped cell rule** (`digits_fill.tern`): the maze block's design on pixels. Every cell of the 30 x 30 grid holds a
state bit; one trit rule shared by all cells and passes reads the cell's state, its ink bit and its 4 neighbours'
states. Trained by coordinate descent on the trits against the exact outside mask after 40 passes (200 images; a
nonzero trit costs 1), it found in one sweep a rule of 17 nonzero trits, 7 wrong cells of 180,000. Decompiled and
checked on all 64 inputs:

```tern
fn fill_step(s: int, ink: int, up: int, down: int, left: int, right: int) -> int {
    return bit(3 * ink < max(3 * ink, up + down + left + right + bit(ink + up > down + right + 1)))
}
```

On background cells (ink 0) that is exactly "a neighbour is outside", the flood fill. On ink cells it should be 0 but
is 1 when the neighbours outside count more than 3 (stray or protruding ink pixels): fixing that costs a trit or two
more than the 7 errors it made on the training images. Validation, images whose 900 cells are all exactly right:

| passes | 1 | 8 | 16 | 20 | 24 | 30 | 40 | 60 |
|---|---|---|---|---|---|---|---|---|
| images (of 10,000) | 0 | 122 | 4,507 | 7,917 | 9,278 | 9,581 | 9,611 | 9,611 |

Unlike the looped MLP every pass helps until the fill completes (it moves one pixel per pass); from 40 passes the
remaining 389 images differ only by the ink-cell error, which never touches a hole: after 60 passes the **hole cells
(background the fill leaves at 0) are exactly right on 70,000 / 70,000 images** (`digits_fill holes`), so the learned
rule is a drop-in for the written flood fill wherever holes are read. Retraining to remove the ink-cell error (a wrong
cell 10x a trit, from the found rule; or a fresh rule with 4 hidden units) did not move: the fix needs two trits
changed at once, and the fresh start fell into the trivial rule.

## What it means

- Written rules carry real structure (holes and endpoints separate 0, 1, 6, 8, 9) but stall near 80%; a pixel MLP
  reaches 97% with no structure anyone can read, even exactly decompiled.
- Exact decompilation scales to real trained nets (784 inputs, 70,000 points), and the code is as long as the
  function: readability has to come from the architecture, not the decompiler.
- Loops pay where the computation has inherent depth (the fill), not for global classification. The design this
  points to: cell rules looped as long as their algorithm needs (fill, thinning), pooling heads over the grid, a small
  trained readout, each part decompiled and checked exact on every image. Not built yet.

## Reproduce

```sh
uv run python -m tern.compiler examples/wire/digits.tern -o build/digits && ./build/digits t1
uv run python -m tern.compiler examples/wire/digits_pix.tern -o build/digits_pix
./build/digits_pix train 64 2000 1 build/pix64 && ./build/digits_pix decompile build/pix64 build/pix64_dec.tern
uv run python -m tern.compiler examples/wire/digits_loop.tern -o build/digits_loop
./build/digits_loop train 32 64 4 16 4000 1 build/loop4 && ./build/digits_loop passes build/loop4
uv run python -m tern.compiler examples/wire/digits_fill.tern -o build/digits_fill
./build/digits_fill train 3 40 200 300 1 build/fill && ./build/digits_fill passes build/fill && ./build/digits_fill holes build/fill
```
