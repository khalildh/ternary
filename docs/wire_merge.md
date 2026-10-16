# wire merge: merging programs in weight space

Question: [wire](wire.md) compiles programs into ternary nets, and ternary forks of one model can be merged
([ties_merge.md](ties_merge.md)). Can the nets of two programs be merged into one net and
[decompiled](wire_decompile.md) back into a program that merges the two?

| what | file |
|---|---|
| deltas, task arithmetic, TIES on trits, plain average, the pointwise three-way merge, a paired-flip trainer | `examples/wire/merge.tern` |
| the program families and the 10 scenarios | `examples/wire/merge_cases.tern` |
| the experiment | `examples/wire/merge_bench.tern` |
| tests | `examples/wire/test_merge.tern`, `tests/test_wire_merge.py` |

```sh
uv run python -m tern examples/wire/merge_bench.tern OUTDIR pairs              # the tables below (~4 min)
uv run python -m tern examples/wire/merge_bench.tern OUTDIR pairs trials=8     # trained forks, counted (~16 min)
uv run python -m tern examples/wire/merge_bench.tern OUTDIR flip               # forks trained with single flips
uv run python -m tern examples/wire/merge_bench.tern OUTDIR parallel           # two unrelated programs side by side
uv run python -m tern.test examples/wire/test_merge.tern                       # ~10 s
```

## Two unrelated programs

Two programs compiled separately have no common base. Wire 37 of one has nothing to do with wire 37 of the
other, and their layouts differ in size and depth, so there is nothing to add up weight by weight. The one
merge that is exact puts them side by side: shared input wires, separate wires for everything else, so the
weight matrices don't overlap. The net computes both, and the decompiler gives both back:

```
side by side: 4 layers, 9 operations, 29 nonzero trits
fn f(a: int, b: int) -> list[int] {
    return [match a > 4 { true => 10, _ => 12 }, 2 * a + b - 3]
}
```

That is a product of the two programs, which the source gives just as well. Chaining them (one's outputs
into the other's inputs, as [wire_graft.md](wire_graft.md) does in a transformer) or dispatching between
them (`w_select`) works the same way. None of these needs the network.

## Three-way merges: a base and two edits

What model merging does is a **three-way merge**: two forks of one base, merged from their deltas to the
base. For programs this is a base program B and two edited versions A and B'. All three are compiled with
**one layout**: each family is built from parameters, every constant any variant uses is created first in a
fixed order, and the layers are pinned. So an edit changes only trits, never the wires. A delta is
`fork − base` per cell, in −2..2.

Merges (as in `phase2/ties_merge.py`):

- **task**: `base + ΔA + ΔB`, clipped to trits.
- **ties**: per cell, the sign of the summed deltas is elected and the agreeing deltas are averaged (rounded
  half away from zero). A cell moved by one fork takes that fork's value. Moved by both the same way, it
  takes that value once. Moved equally far in opposite directions, it keeps the base trit.
- **avg**: no base, `sign(A + B)`: the rounded mean of the two nets.

Each merged net is compared with two references:

- **= AB**: the *source merge*, the program with both edits applied, written by hand (none when the edits
  conflict in the source).
- **= pointwise**: the *pointwise three-way merge* of the outputs. At each input, take the fork that changed
  the base's output; if both changed it to the same value, take that; if they changed it to different
  values, it is a conflict. This is the merge one would get from the forks' behavior alone, with no source.
  It is scored on its non-conflict test points.

The scenarios (four families; tests on wider ranges than training, as in [wire.md](wire.md)):

| scenario | base | A | B | source merge | cells moved A / B / both |
|---|---|---|---|---|---|
| sel-arms | `if a > 4 { 10 } else { 12 }` | then 10 → 13 | else 12 → 9 | `a > 4 ? 13 : 9` | 2 / 4 / 0 |
| sel-thr-arm | same | threshold 4 → 6 | then 10 → 13 | `a > 6 ? 13 : 12` | 4 / 2 / 0 |
| sel-same | same | threshold 4 → 6 | the same edit | `a > 6 ? 10 : 12` | 4 / 4 / 4 |
| sel-thr-thr | same | threshold 4 → 6 | threshold 4 → 2 | conflict | 4 / 4 / 2 |
| lin-terms | `2a + b - 3` | 2a → 3a | −3 → +1 | `3a + b + 1` | 1 / 2 / 0 |
| lin-coef | same | 2a → 3a | 2a → −a | conflict | 1 / 1 / 0 |
| max4-leaves | `max(max(a,b), max(c,d))` | max(a,b) → min | max(c,d) → min | `max(min(a,b), min(c,d))` | 3 / 3 / 0 |
| max4-nested | same | max(a,b) → min | the root → min | `min(min(a,b), max(c,d))` | 3 / 3 / 0 |
| table-entries | `[28,-44,0,60,7][i]` | t[1] → −40 | t[3] → 50 | both | 2 / 2 / 0 |
| table-same | same | t[3] → 50 | t[3] → 66 | conflict | 2 / 2 / 1 |

### Compiled forks: the deltas the compiler gives

Trits from AB, then agreement on the test points with AB / with the pointwise merge (`pairs` run; the
compiled rows don't depend on the method):

| scenario | task | ties | avg | conflict points | decompiled ties merge |
|---|---|---|---|---|---|
| sel-arms | 0, 100% / 100% | 0, 100% / 100% | 3, 0% / 0% | 0% | `match a > 4 { true => 13, _ => 9 }` |
| sel-thr-arm | 0, 100% / 100% | 0, 100% / 100% | 3, 58% / 57% | 2.5% | `match a > 6 { true => 13, _ => 12 }` |
| sel-same | 2, 95.1% / 95.1% | 0, 100% / 100% | 0, 100% / 100% | 0% | `match a > 6 { true => 10, _ => 12 }` (task: `a > 2`) |
| sel-thr-thr | -, - / 95.1% | -, - / 95.1% | -, - / 95.1% | 0% | `match a > 8 { ... }` (task: `a > 4`, the base) |
| lin-terms | 0, 100% / 50% | 0, 100% / 50% | 2, 2.4% / 0% | 95.1% | `3 * a + b + 1` |
| lin-coef | -, - / 100% | -, - / 100% | -, - / 100% | 97.6% | `b - 3` |
| max4-leaves | 0, 100% / 43.5% | 0, 100% / 43.5% | 4, 5.6% / 10.2% | 0% | `max(min(a, b), min(c, d))` |
| max4-nested | 0, 100% / 14.5% | 0, 100% / 14.5% | 4, 4.7% / 12.5% | 12.3% | `min(min(a, b), max(c, d))` |
| table-entries | 0, 100% / 100% | 0, 100% / 100% | 2, 96.7% / 96.7% | 0% | `match i { 0 => 28, 1 => -40, 3 => 50, 4 => 7, _ => 0 }` |
| table-same | -, - / 100% | -, - / 100% | -, - / 100% | 1.6% | `match i { ..., 3 => 116, ... }` (task: `3 => 56`) |

- **Edits on different cells merge into the source merge exactly**, with either rule: 0 trits from AB in all
  six such scenarios, and the decompiler prints the merged program. That includes edits that interact in
  meaning. In sel-thr-arm, A's threshold and B's arm overlap at a = 5, 6. In max4-nested, B's edit acts on
  the output of A's. The compiled net is a sum of small, local per-operation encodings, so a weight delta is a
  textual patch, and patches on different cells commute.
- **A weight merge is a source merge, not a pointwise merge.** Where the edits interact through a shared
  downstream operation, the two differ. For max4-leaves the source merge `max(min(a,b), min(c,d))` agrees
  with the pointwise merge of the outputs on only 43.5% of the inputs, and for max4-nested on 14.5%. The
  merged net follows the program text, not the forks' behavior.
- **The same edit in both forks**: TIES applies it once (exact). Task arithmetic adds it twice and clips: the
  threshold cell goes from −1 to +1 and the new one saturates at −1, so the gate reads `a + 4 − 6` and the
  merged program is `a > 2`, not `a > 6`.
- **Conflicting edits get resolved silently and deterministically, never reported.** Constants are one-hot
  over constant cells, so edits of one constant add up under task arithmetic: 4 → 6 and 4 → 2 give
  6 + 2 − 4 = 4 (the edits cancel: the merged net *is* the base), and 60 → 50 and 60 → 66 give 56. A
  coefficient conflict (2a → 3a, 2a → −a) gives 3 − 1 − 2 = 0: `b − 3`. TIES sees the move that both forks
  share (the old constant's cell switched off) as an agreement and makes it once, then keeps both new
  cells: `a > 8` (6 + 2) and `116` (50 + 66). Neither rule can say "conflict". The decompiler is what makes
  the result readable.
- **Without the base (avg) it fails**, except where the forks are equal (sel-same). In table-entries (96.7%)
  `sign(A + B)` keeps both the old and the new constant cell of each edited entry: t[1] = −44 − 40 = −84 and
  t[3] = 60 + 50 = 110, wrong on those two inputs.

### Trained forks: the deltas training finds

Here the forks are not compiled. Each one is the base trained on its edited program's examples, with trit
moves only (`train_pairs` in `merge.tern`). Each step ranks the live cells by |G| / rms(G), tries the best 16
one at a time in both directions and every pair of the best 32 in all four direction combinations, and makes
the move that lowers the training loss most.

Pairs are needed. Moving a constant from one cell to another is two trits, and either half alone raises the
loss. In the single run, the curvature-gated single flips of `recover.tern` (`flip`) give 8 of the 20 forks
right on the test set, 2 of them the compiled delta exactly; `pairs` gives 10, 8 exactly. Taking a single flip whenever one helps also fails: it often lowers the loss part of the way
and blocks the pair that would reach 0. So `pairs` compares singles and pairs at every step. Annealed
coordinate descent (`trit_train.tern`, `anneal`) is no better: on sel-thr-arm it doesn't move fork A at all
and moves fork B by 18 trits, ending 56.8% right on the test set.

8 trials (`trials=8`; each trial trains on a random 80% of the training inputs). A fork counts as right when it
computes its program on every test point; a merge is right when it equals AB on every test point (for
source conflicts: the pointwise merge on its points):

| scenario | edit cost A / B (trits) | fork A right / B right / both | both are the compiled deltas | merge right (task / ties) | when both forks are right |
|---|---|---|---|---|---|
| sel-arms | 2 / 4 | 5 / 0 / 0 | 0 | 0 / 0 | - |
| sel-thr-arm | 4 / 2 | 0 / 5 / 0 | 0 | 0 / 0 | - |
| sel-same | 4 / 4 | 0 / 0 / 0 | 0 | 0 / 0 | - |
| sel-thr-thr | 4 / 4 | 0 / 0 / 0 | 0 | 0 / 0 | - |
| lin-terms | 1 / 2 | 8 / 8 / 8 | 0 | 8 / 8 | 8 / 8 |
| lin-coef | 1 / 1 | 8 / 8 / 8 | 0 | 8 / 8 | 8 / 8 |
| max4-leaves | 3 / 3 | 3 / 0 / 0 | 0 | 0 / 0 | - |
| max4-nested | 3 / 3 | 3 / 0 / 0 | 0 | 0 / 0 | - |
| table-entries | 2 / 2 | 7 / 7 / 6 | 6 | 6 / 6 | 6 / 6 |
| table-same | 2 / 2 | 7 / 7 / 7 | 7 | 8 / 8 | 7 / 7 |

(lin-coef and table-same have no source merge, and their pointwise merge is defined only where one edit leaves
the output alone: 2.4% and 98.4% of the test points. lin-coef's "right" is therefore a weak test.)

The single run (full training set; forks A / B: trits moved, test agreement with their program, trits from the
compiled fork):

| scenario | fork A | fork B | trained ties merge, decompiled | = AB |
|---|---|---|---|---|
| sel-arms | 2, 100%, 0 | 4, 55.6%, 6 | `return 9` | 55.6% |
| sel-thr-arm | 0, 97.5%, 4 | 2, 100%, 0 | `match a > 4 { true => 13, _ => 12 }` | 97.5% |
| lin-terms | 2, 100%, 3 | 2, 100%, 0 | `3 * a + b + 1` | 100% |
| lin-coef | 2, 100%, 3 | 1, 100%, 0 | `b - a - 3` (compiled forks: `b - 3`) | - |
| max4-leaves | 5, 97.1%, 5 | 5, 91.6%, 5 | a 2-line expression | 31.4% |
| table-entries | 2, 100%, 0 | 2, 100%, 0 | `match i { 0 => 28, 1 => -40, 3 => 50, 4 => 7, _ => 0 }` | 100% |

- **When the trained forks are right, their merge is right**: 8/8 (lin-terms), 6/6 (table-entries), with task
  and TIES. In the table the trained deltas are the compiled ones exactly. In lin they are not. The compiled
  edit 2a → 3a drops the −a term (`3a = a + a + a` is a ladder wire). The trained fork instead switches off
  one copy of a inside the ladder and doubles the ladder's gate, which turns 3a into 4a, and keeps the −a:
  4a − a, 3 trits from the compiled fork. It still merges correctly because it touches cells the other fork
  doesn't. Where the trained delta differs from the compiled one, a source
  conflict is resolved differently: lin-coef gives `b − a − 3` from trained forks against `b − 3` from compiled
  ones.
- **The bottleneck is training the forks, not merging them.** An edit the compiler writes in 1-2 trits is
  learned (lin, table, sel's then-arm: one move). Edits that cost 3-4 trits are not: a threshold is a constant
  read by two gate rows, an else-constant is read by two rows, and min ↔ max rewrites a 3-cell row. The
  trainer stops (0 moves) or fits the training range with something else that fails wider (fork B of
  sel-arms: 55.6% on the test set, and its merge decompiles to `return 9`). A merge then inherits every error of
  either fork, and errors compound. Max4's forks are 97% and 92% right, their merge 31%.
- **Healing toward the pointwise merge** (the trained TIES merge trained further on the pointwise merge's
  non-conflict training examples) fixes nothing structural. Where the pointwise merge is not the source
  merge, it moves away from AB. lin-terms is healed from `3a + b + 1` (= AB) to
  `2 * a + b + 2 * a * max(-a + 1, 0) + 1`, which fits the few points the pointwise merge defines
  (a = 0: 100%) and agrees with AB on 2.4%.

## Conclusion

- **Two unrelated programs don't merge in weight space.** There is no shared base, and the layouts don't
  align. The only exact combinations are side by side, chained or dispatched, and they are the same as
  combining the source.
- **Two edits of one base program do**, and better than for trained LLMs. With the compiler's deltas, task
  arithmetic and TIES give exactly the net of the program with both edits whenever the edits touch different
  cells, even when the edits interact in meaning, and the decompiler gives that program back. Weight space
  behaves like source control here: deltas are patches, and patches on different cells commute.
- **It is a textual merge, not a semantic one**: it computes the source merge, which can differ a lot from
  merging the forks' input/output behavior (14-44% agreement on max4). And it has no notion of conflict. The
  same constant edited twice is resolved by arithmetic, the edits adding up (task: 4 → 6 and 4 → 2 give back
  4; TIES: 8). The same edit made twice is applied twice by task arithmetic. TIES is the better rule for
  the second problem, and neither rule solves the first.
- **Merging trained forks works exactly as far as training them does.** Every pair of correct trained forks
  merged into the right program (14 of 14 trials with a source merge: lin-terms, table-entries). But only edits the compiler encodes in at most
  2 trits were learned. Constants read by two rows (thresholds, select arms) and operator swaps were not, so
  most semantically interesting scenarios couldn't be tested with trained forks. Training them needs moves
  over 3-4 trits at once, the same barrier the program recovery benchmark in [wire.md](wire.md) hit
  beyond 1-2 scrambled trits.
