# wire: tern programs as exact ternary-weight nets

`examples/wire/wire.tern` turns integer programs into neural networks whose weights are all
trits, with no training: the idea of [handwired](https://github.com/chenglou/handwired) (JavaScript
→ matmul + ReGLU over float32), done in tern with exact integers and ternary weights.

## Model

A circuit is a list of wires: inputs, constant cells, and operations. Every operation is a ReGLU
of two affine forms over earlier wires,

    wire = (Σ ±1 · left wires) · relu(Σ ±1 · gate wires)

A plain sum is a ReGLU gated by the constant 1, a constant term is a +1 on a constant cell, and a
coefficient outside -1..1 is written in balanced ternary over a ladder of wires 3^k · x (each
3^k · x is 3^(k-1) · x plus two copies of it). So **every weight is -1, 0 or +1**.

`w_compile` groups operations by depth into layers. A layer is

    v[idx] = (Wl @ v) * relu(Wg @ v)          Wl, Wg: trit matrices over the wire vector v

the shape of a GLU feed-forward block with ReLU in place of SiLU. `w_run` runs the net with the
tensor ops (`trit @ int64`, `scatter_add`); `w_ref` evaluates the circuit one wire at a time on
ints. The tests check both against the same program in plain tern.

## Building blocks

| tern | circuit | layers |
|---|---|---|
| `a + b`, `k * a + c` (any integer k) | `w_add`, `w_lin(c, [(a, k)], c0)` | 1 (+2 per ladder step) |
| `a * b` (two runtime values) | `a·relu(b) - a·relu(-b)`: `w_mul` | 2 |
| `a >= b`, `a > b`, `==` (0 / 1) | `relu(d+1) - relu(d)`, d = a - b: `w_ge`, `w_gt`, `w_eq` | 2 |
| `a <=> b` (-1 / 0 / 1) | `relu(d+1) - relu(d-1) - 1`: `w_cmp` | 2 |
| `if c { on } else { off }` | `off + (on - off)·relu(c)`: `w_select` | 2 |
| `min`, `max`, `abs` | `a - relu(a-b)`, `b + relu(a-b)`: `w_min`, `w_max`, `w_abs` | 2 |
| `&`, `\|`, `-` on logic (true 1, unknown 0, false -1) | min, max, negation: `w_and`, `w_or`, `w_not` | 2 / 1 |
| `table[i]` | one-hot `R(j) - 2R(j+1) + R(j+2)`, R(m) = relu(i-m+1), times the entry: `w_index` | 3 |
| max of a list | tree of `w_max`: `w_max_list` | 2·log2 n |
| a loop | unrolled: every step builds its wires (`gcd_circuit` in the tests) | per step |

Because the values are exact integers, a comparison is exact for every pair of integers with no
declared ranges. Most of handwired's float32 machinery (rounding atoms, sign cascades, the 2^24
limit) isn't needed. Values are int64 in the net: keep them in range.

## Example

```
from wire import w_new, w_input, w_const, w_compile, w_run
import wire
let c = w_new()
let a = w_input(c)
let r = wire.w_select(c, wire.w_gt(c, a, w_const(c, 4)), w_const(c, 10), w_const(c, 12))
let net = w_compile(c)
print(w_run(net, [5])[r])     # 10: a 4-layer net with 16 trit weights
```

`uv run python -m tern examples/wire/demo.tern` prints the size of a few nets (a conditional,
Kleene logic, max of 16, gcd unrolled 20 steps, a polynomial);
`uv run python -m tern.test examples/wire/test_wire.tern` runs the tests.

Compiled circuits as the initialization of a trained ternary net (experiment, results):
[docs/wire_init.md](wire_init.md) (`examples/wire/init.tern`, `init_experiment.tern`, `test_init.tern`; these
import `examples/trit_update.tern`, so run them with `TERN_PATH=examples`).

The reverse, a net back into tern source, is [wire_decompile.md](wire_decompile.md)
(`examples/wire/decompile.tern`).
Merging programs in weight space (a base and two edits compiled into one layout, the forks' trit deltas merged by
task arithmetic or TIES, compiled or trained forks, then decompiled): [wire_merge.md](wire_merge.md)
(`examples/wire/merge.tern`, `merge_bench.tern`).

Proving an evaluation: [wire_stark.md](wire_stark.md) turns one run of a compiled net into a STARK
proof that "the net with this hash maps these inputs to these outputs" (`examples/wire/stark_export.tern`
writes the net and its trace; the prover and verifier are in `wire_stark/`).
SHA-256 as an exact circuit: [wire_sha256.md](wire_sha256.md), one block in one 260-324-level forward pass (bits,
multi-operand adds without carry chains; the NIST vectors, a million 'a's, proved by wire_stark in 17 segments) and
round-serial through the context as a compiled tool, `<|sha|> BYTES <|sha_go|>` (38 levels, 816 positions per block)
(`examples/wire/sha256_wire.tern`, `sha256_net.tern`, `sha_tool_net.tern`).
A plain trit layer y = W x compiled to shared additions with no weight arrays: [weight_compiler.md](weight_compiler.md).
Theorems for the gadgets and `learn` blocks over trit-weight layers (the `adapt` module): [wire_proofs.md](wire_proofs.md)
(`examples/wire/proofs.tern`, `learn_wire.tern`).
A proved patch inside the integer model (a compiled adder, silent elsewhere bit for bit): [wire_patch.md](wire_patch.md).
The trained integer hybrid itself as wire nets (runs/next6's linear maps, triadic FFN, a whole block with attention
and a small whole model, bit for bit against the spec, with measured sizes and the whole forward extrapolated):
[wire_model.md](wire_model.md) (`examples/wire/wbig.tern`, `wgad.tern`, `wnet.tern`, `wmodel_run.tern`).

## Limits and next steps

- Both branches always run and loops are unrolled, so a net grows with the steps it takes; a
  `while` loop needs a bound. No strings, lists of runtime length, maps or recursion. The wire VM
  [wire_vm.md](wire_vm.md) (`examples/wire/vm.tern`, `vmc.tern`) lifts the first two: a program runs as steps of
  one constant-size step net (gcd: 6 layers for any inputs, against 4 layers per unrolled step), memory is exact
  attention over the history of writes, and a subset of tern source (functions, recursion, nested loops, lists)
  compiles into it, printing what the interpreter prints.
  [looped_wire.md](looped_wire.md) runs a data-parallel step instead: tern step rules compiled into one looped
  trit-weight transformer block (attention heads read the neighbours), Maze-Hard 1,000 / 1,000.
- Layers are dense over the whole wire vector (fine up to a few thousand wires); the operations
  are very sparse, so a sparse or gathered layout is the next step for large circuits.
- Comparisons are step functions: their gradient is 0 almost everywhere, so a compiled net
  would be fine-tuned with trit updates, not backprop through the decisions. The next section
  measures how far that gets.
- The other direction: [wire_transformer_programs.md](wire_transformer_programs.md) trains small
  trit-weight transformers (hard attention, ReGLU MLP) and decompiles them into tern programs.
- How much of such a model is code and how much is data (algorithms vs memorized facts): [code_vs_knowledge.md](code_vs_knowledge.md).
- Grafting a compiled module into a ternary transformer (the residual stream as the wire vector, attention as
  the index read, and learning the read-in / read-out with the trit update): [wire_graft.md](wire_graft.md).

## Program recovery: a ground-truth benchmark for the trit trainer

A compiled net is a ternary net whose exact weights are known, so it is a target for the
project's latent-free trit training with the answer in hand: scramble k of its trits, train on
input / output examples produced by running the original tern program, and see whether the
original weights, or at least the function, come back. `examples/wire/recover.tern` is the
trainer, `examples/wire/recover_bench.tern` the experiment,
`examples/wire/test_recover.tern` the tests.

### The trainer (`recover.tern`)

- **Forward**: per layer `v[idx] = (Wl v) * relu(Wg v)` on the whole training set at once
  (`v`: wires × examples, int64), the `Wl` / `Wg` as `ptrit` tensors (a trainable copy of the
  compiled net). Wire values are clamped to ±2^20 (a scrambled net can square its values layer
  after layer); the clamp has derivative 0 where it bites.
- **Loss**: Σ (output − target)^2 over the output wires and examples.
- **Backward** (`backward`): exact integers. With E = outputs − targets, per layer from the last,
  `dy = dV[idx]`, `dl = dy · relu(g)`, `dg = dy · l · [g > −margin]`, `dWl = dl @ vᵀ`,
  `dWg = dg @ vᵀ`, `dV += (Wlᵀ dl + Wgᵀ dg)` on the columns computed before the layer. `margin` 0 is
  the exact derivative (ReLU′(0) = 0); `margin` m > 0 lets the error through gates that are
  just shut (a straight-through window, one of the tricks below). If the errors would leave
  2^30 they are shifted right (counted; never on the nets here). Tested against float64
  finite differences on random nets.
- **What is trained**: every Wl and Wg cell of every operation row whose column is computed
  before the layer ("live" cells). Inputs and constant cells have no rows and are never
  trained; a non-live cell reads a wire that is still 0 and gets gradient 0. Damage is done
  only in rows the output depends on (an unrolled gcd computes a last `b` nobody reads).
- **Updates**, weights trits at all times, no float or latent weights:
  - `u`: the project's trit update itself, `examples/trit_update.tern` (`U.update` on each
    ptrit matrix: int8 accumulators −4..4, RMS normalizer, threshold at level 2, stochastic
    rounding; eta 16384 (0.25), gamma 512), full batch. (`examples/wire/trit_update.tern` is a
    symlink to it, since imports resolve next to the importing file.)
  - `flip`: a simpler flip-based variant for these tiny nets: rank the cells by |G| / rms(G)
    of their matrix, try the best 16 moves `w ← w − sign(G)` and keep the one that lowers the
    training loss most (none: stuck).
  - `-gn`: **curvature-gated gradient.** A trit step is not small: moving w by d = ±1 changes
    the loss by 2·G·d + H·d² with H the diagonal Gauss-Newton curvature Σ (∂out/∂w)², exactly so
    when the output is linear in w. H comes from a backward pass of the output itself
    (`curvature`: H = J² @ (v²)ᵀ, integers). The signal becomes sign(G)·max(0, 2|G| − H): only
    cells where a whole trit step is predicted to help. Input columns carry |v| up to the data
    range, so their first-order gradient is large but the step overshoots; the gate removes
    them. Used with either update (`flip-gn`, `u-gn`).
  - `search`: the reference without gradients: every step tries every live cell at both
    other trits and keeps the best (greedy single-flip search, 2 forward passes per cell).
    Tells whether a failure is the gradient's or the landscape's.

### The experiment

Eight programs (in plain tern in `recover_bench.tern`, the targets computed by running them):

| program | layers | wires | live cells (damageable) | train / test examples |
|---|---|---|---|---|
| `ge`: a >= b | 2 | 6 | 22 (22) | 169 (a, b in -6..6) / 1681 (-20..20) |
| `sel`: a > 4 ? 10 : 12 | 4 | 11 | 78 (78) | 21 / 121 |
| `minmax`: min and max of a, b | 2 | 7 | 32 (32) | 169 / 1681 |
| `max4`: max of 4 | 4 | 11 | 86 (86) | 150 random in -9..9 / 600 in -40..40 |
| `max8`: max of 8 | 6 | 23 | 406 (406) | 150 / 600 |
| `gcd1`, `gcd2`: 1 or 2 unrolled subtraction-gcd steps | 4, 8 | 16, 28 | 192 (96), 672 (432) | 144 (1..12) / 900 (1..30) |
| `table`: [28, -44, 0, 60, 7][i], 0 outside | 3 | 32 | 658 (610) | 13 (i in -3..9) / 61 (-30..30) |

Damage: k = 1, 2, 4, 8 random damageable cells each set to one of the two other trits, or one
random layer re-initialized ("layer": its damageable cells random, nonzero with the layer's own
density). 8 trials per (program, damage) for the flip methods and search (64 per row below; search
at most 30 steps), 4 for the trit update on 4 programs (it is slow in the interpreter; 150 steps). Measured: **exact**
(every live cell equal to the compiled net), **function** (all training / all test examples
right, any weights), steps, and at the start, the gradient at the damaged cells: does −G point
toward the original trit, is it 0, or does it point away; "blind": no damaged cell has a
gradient toward its original value.

`uv run python -m tern examples/wire/recover_bench.tern flip-gn 8` prints the per-program table
(methods: `u`, `flip`, `search` with options `-gn`, `-m2`, `-edge`, `-e<eta>`, `-s<steps>`;
`unfreeze`). The tables below are from `flip 8`, `flip-gn 8`, `flip-gn-m2 8`, `flip-gn-edge 8`,
`search-s30 8`, `u-s150 4 ge sel minmax max4`, `u-gn-s150 4 ge sel minmax max4` and `unfreeze 1`
(interpreter, seeded: reproducible; the whole set takes about 1.5 hours here, mostly `search` and `u`).

### Results

Totals over the 8 programs (64 trials per cell; exact / function on the test set):

| damage | gradient at damaged cells: toward / 0 / away | blind starts | `flip` | `flip-gn` | `flip-gn-m2` | `search` |
|---|---|---|---|---|---|---|
| k=1 | 81% / 18% / 0% | 8/64 | 20 / 32 | 34 / 53 | 35 / 55 | 42 / 64 |
| k=2 | 57% / 37% / 5% | 15/64 | 9 / 15 | 15 / 27 | 15 / 29 | 22 / 39 |
| k=4 | 53% / 34% / 12% | 11/64 | 1 / 3 | 1 / 10 | 1 / 12 | 2 / 16 |
| k=8 | 44% / 40% / 15% | 11/64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 4 |
| layer | 26% / 59% / 13% | 16/64 | 0 / 3 | 1 / 10 | 0 / 10 | 0 / 10 |

The project's trit update, on ge, sel, minmax and max4 (16 trials per row, 150 steps;
`flip-gn` on the same 4 programs, 32 trials, for comparison):

| damage | `u` exact / function | `u-gn` exact / function | `flip-gn` exact / function | `u`: final distance (mean, max4) |
|---|---|---|---|---|
| k=1 | 0 / 0 | 2 / 4 | 24 / 26 (of 32) | 59.8 |
| k=2 | 0 / 1 | 0 / 1 | 12 / 14 | 54.0 |
| k=4 | 0 / 0 | 0 / 0 | 1 / 5 | 52.2 |
| k=8 | 0 / 0 | 0 / 0 | 0 / 0 | 41.0 |
| layer | 0 / 0 | 0 / 1 | 1 / 6 | 39.2 |

`flip-gn` per program (exact / function on the test set, of 8; steps ≈ k when it works):

| program (layers) | k=1 | k=2 | k=4 | k=8 | layer |
|---|---|---|---|---|---|
| ge (2) | 6 / 6 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 1 |
| minmax (2) | 6 / 6 | 6 / 7 | 1 / 4 | 0 / 0 | 1 / 2 |
| table (3) | 1 / 7 | 0 / 6 | 0 / 2 | 0 / 0 | 0 / 0 |
| sel (4) | 4 / 6 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 3 |
| max4 (4) | 8 / 8 | 5 / 5 | 0 / 0 | 0 / 0 | 0 / 0 |
| gcd1 (4) | 0 / 7 | 0 / 1 | 0 / 2 | 0 / 0 | 0 / 3 |
| max8 (6) | 6 / 7 | 2 / 4 | 0 / 1 | 0 / 0 | 0 / 0 |
| gcd2 (8) | 3 / 6 | 1 / 2 | 0 / 0 | 0 / 0 | 0 / 1 |

(table k=1 / k=2 include 3 and 1 damages that changed nothing on the data; gcd2 k=1 one.)

**Unfreeze** (`unfreeze`): from the exact weights the loss is 0, so the gradient is exactly 0;
200 steps of the trit update (not stopping at loss 0) move no trit on any of the 8 programs: the
compiled net is an exact fixed point. It is not a robust one: with **one** training label off
by 1, 200 steps of `u` move 21 (sel), 113 (max4), 231 (max8), 73 (gcd1), 189 (gcd2), 318
(table) trits and the program is gone on the test set (ge and minmax: no flip in 200 steps).

**Tricks.** Widening the gate derivative (`-m2`: ReLU′ = 1 for g > −2) turns some zero gradients
into useful ones (blind starts 8 → 3 of 64 at k = 1, 15 → 9 at k = 2) and helps a little (k=1:
55 vs 53 functional, minmax and gcd1 8/8). Training data concentrated at the decision
boundaries (`-edge`: pairs with |a − b| ≤ 1, inputs around the thresholds) does not help: it
gives the gradient no more information (blind starts 11 at k = 1) and fewer examples, and the
function found often fits the training set but not the test set (k=2: 30 functional on train,
18 on test; gcd2: 6/8 on train, 0/8 on test).

### Conclusion

- **Does trit training recover compiled programs?** Only small damage. With the
  curvature-gated flips, one scrambled trit is repaired in one step in 53 of 64 trials (34 exactly,
  the rest with other weights that compute the same function on all test inputs), two in 27 of
  64; at 4 scrambled trits 10 of 64, at 8 none, and a re-initialized layer 10 of 64. Steps are ≈ k
  when it works: it either walks straight back or gets stuck.
- **The project's trit update as is fails here, even at k = 1** (0 of 16 on 4 programs), and it
  drifts away from the solution (final distance 40-60 trits on max4 from k = 1). The reason is
  visible in a trace: all cells whose normalized gradient is of the same size cross the
  threshold together, so after a few steps several trits flip at once and the loss jumps (ge,
  k=1: 4 trits flip in one step, the loss goes 12740 → 154574, the next step flips 11 more). In a large net with minibatches many small
  simultaneous moves average out; in a 20-cell exact net every flip is a big change of the
  function. Gating the gradient by the curvature helps it a little (4 of 16 at k = 1).
- **The gradient is mostly right, the landscape is the barrier.** At the damaged cells −G points
  to the original trit in 81% of the cases at k = 1 and is never wrong there; ranking by the
  curvature-gated gradient and trying 16 cells gets most of what trying every cell at both other
  trits gets (`search`: 64, 39, 16, 4 functional repairs at k = 1, 2, 4, 8 against 53, 27, 10, 0;
  at k = 1 search always succeeds by construction, the flips miss where one trit step against G
  cannot reach the original, −1 ↔ +1, or the gradient there is 0). Even exhaustive greedy
  single-flip search gets stuck from k = 2 on (it fails 25 of 64 at k = 2): two
  damaged trits interact (each fix alone does not lower the squared error, or a third,
  compensating flip lowers it more), so the loss has local minima one flip apart from the
  solution.
- **Zero gradients are real and common.** ReLU gates that the damage shut off pass no error:
  18% of the damaged cells at k = 1, 37-40% at k = 2..8, 59% for a re-initialized layer, and 8-16
  of 64 trials start "blind". The step-function comparisons are exactly where this happens (sel:
  6/8 blind at k = 2).
- **Exact recovery is ill-posed** for programs with redundant wires: gcd1 is repaired
  functionally in 7/8 at k = 1 but never exactly; table often finds another weight set (final
  distance 3-12) that computes the same lookup. Where it works, the recovered function generalizes
  from the small training range to the 2-3× wider test range (train and test columns agree) except
  with the boundary-only data.
- **Depth** matters less than the program's structure: max-trees recover best (max4: 8/8 at k = 1,
  5/8 at k = 2; max8, deeper and 5× larger: 6/8 and 2/8), the comparison / select programs worst
  (sel, ge at k = 2: 0-1 of 8), and the 8-layer gcd2 is about as hard as the 2-layer ge.

So compiled programs are a useful, sharp benchmark: they show that the trit update's
simultaneous-flip dynamics need many small, averaged moves to work, that a trit step needs a
second-order criterion (the curvature gate lifts the flips from 32 to 53 of 64 functional
  repairs at k = 1), and that
beyond 1-2 damaged trits single-flip descent on these step-function nets is stuck however good the
gradient; recovering them would need multi-flip moves or a smoother surrogate of the comparisons.
