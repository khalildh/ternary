# Looped wire: tern step rules compiled into a looped trit-weight transformer

A per-cell update rule, written in plain tern, compiled into one transformer block that runs in a loop. The attention
heads read each cell's neighbours exactly; the feed-forward layers are the rule, compiled to ReGLU units with weights in
{-1, 0, +1}. On Maze-Hard (sapientinc/maze-30x30-hard-1k) the block solves **1,000 of 1,000 test mazes**, every one with
exactly the dataset's path, and it solves generated 60 x 60 and 100 x 100 mazes it was never checked on. The idea follows
Looped Weight-Space Programming (Elsayed, Heakl et al., MBZUAI, 2026), where an LLM wrote looped transformers' weights
by hand; here the weights come from a compiler, are trits with integer activations, and their correctness is checked
exhaustively against the tern source, with proved theorems for the rule.

| part | file |
|---|---|
| the compiler: integer tern functions -> wire circuits | `examples/wire/lower.tern` |
| one looped block: attention heads (one-hot, mean, group), the compiled FFN, a batched pass | `examples/wire/looped.tern` |
| the maze rule, with theorems | `examples/wire/maze_rule.tern` |
| the maze block: fields, heads, embedding, the exhaustive check, the runner, generated mazes | `examples/wire/maze_block.tern` |
| the command line (verify, run on Maze-Hard, generated mazes) | `examples/wire/maze_loop.tern` |
| minimum circuits: classes A / A', two layers, CEGIS, `minimize()` | `examples/wire/minsearch.tern` (CLI `minsearch_cli.tern`) |
| the maze block's variants side by side, each checked | `examples/wire/maze_variants.tern` |
| a candidate maze rule with the minimum pieces, all theorems proved | `examples/wire/maze_rule_min.tern` |
| the circuit search as a looped block, run on itself | `examples/wire/search_rule.tern`, `examples/wire/search_block.tern` |
| the rule recovered from traces of breadth-first search; the visited-bit rule it found | `examples/wire/trace_rule.tern`, `examples/wire/maze_rule_bit.tern` |
| tests | `examples/wire/test_looped.tern`, `tests/test_looped_wire.py` |

```sh
uv run python -m tern.compiler examples/wire/maze_loop.tern
./examples/wire/maze_loop verify                       # the compiled FFN == maze_rule.tern on every input of each cone
./examples/wire/maze_loop run TEST.csv [N] [BATCH]     # Maze-Hard's test.csv (Hugging Face: sapientinc/maze-30x30-hard-1k)
./examples/wire/maze_loop gen 100 40 2                 # generated 100 x 100 mazes
```

## The compiler (`lower.tern`)

`lower.lw_call(c, prog, "step_d", [wires])` builds a function of a tern source file into a wire circuit. The source is
parsed by tparse (the tern parser written in tern), so the functions are the ones the interpreter runs and the prover
proves theorems about. The subset: int parameters, `let`, assignment, `if` / `else if` / `else`, `return`, calls
(inlined), `+ - *`, comparisons, `&& || & |`, `for` loops with constant bounds (unrolled), list literals read and
written by constant index, `len`. `while` is refused with the reason: a loop of data-dependent length has no fixed
depth, so it becomes the looped block's passes instead.

The circuits are shallow:
- **Linear forms.** Every int is kept as `sum c_i wire_i + k`; `+ - ` and constant multiples cost no layer, they only
  change the terms a later ReGLU unit reads.
- **One-layer steps.** `x >= y` is `relu(d + 1) - relu(d)`; `==` four units in parallel; `a && b && c` is
  `relu(sum - (n - 1))`, `a || b || c` is `sum - relu(sum - 1)`; a product two units; a select one.
- **Returns as a one-hot choice.** A function's value is `sum_i v_i relu(pc_i - sum_{j<i} pc_j)` (pc_i: the conjunction
  of the branch conditions above return i): one layer however many returns, so a loop that returns on its first match
  is not a chain of selects. After an `if` whose one branch always returns, the code below runs on the other branch
  with no select.
- **Copies instead of ladders.** A coefficient of 2..4 is that many copies of the unit in the same layer (shared by
  every form that needs them), not wire's 3^k ladder.

The maze block went from 37 layers (select chains, every `+` its own layer) to 9 with these. Options:
`reglu(l, g)` / `relu(x)` are one unit each (for hand-written or searched pieces); `lw_set_overrides(src)` lowers a
replacement for named functions (minimum pieces); `lw_set_cse(true)` hash-conses identical units.

## The looped block (`looped.tern`)

Every token carries a residual vector of integer fields. One pass is

    x <- x + sum_h Wo_h softmax(32 (Wq_h x) . (Wk_h x_j)) Wv_h x_j      (attention)
    x <- x + FFN(x)                                                     (the compiled circuit, residual)

with trit `Wq Wk Wv Wo` and the model's integer softmax (iexp, normalized to Q30). Three kinds of heads:
- **one-hot** (a neighbour read): the right key wins by at least 1, so by 32 after scaling; `iexp` puts exactly 0 on every
  other key and the normalized weight is exactly 2^30. Checked on every query of every maze (`lb_head_index`).
- **mean** (no query / key weights): every score is 0, so the softmax is exactly uniform; the head writes p times the
  sequence's sum (in Q30, so one 1 among 1,024 tokens is about 2^20, never rounded to 0): an exact count.
- **group** (scores -(id_q - id_k)^2): exactly uniform over the tokens with the query's id: a per-group sum.

The heads read only fields no pass writes (positions), so the key each query picks is found once and the later passes
gather; the first pass checks the gather against the full attention.

## The maze block

Tokens: one per cell, with a ring of walls (32 x 32 for Maze-Hard's 30 x 30). Fields: position (`1 r c 2r 2c r^2+c^2`),
`kind` (open, wall, start, goal), `d` (0 unvisited, else 1 + distance to the goal mod 3), `p` (pointer: none, down, left,
right, up), `path`, 12 scratch fields (each head's read), and the halt fields `ch`, `any`, `done`.

The rule (`maze_rule.tern`, plain tern): an unvisited open cell next to a visited one takes its distance + 1 (mod 3) and
points at the first visited neighbour (all visited neighbours were visited in the same earlier pass, so each is one step
closer); the start joins the path once visited; a cell joins it when a neighbour on the path points at it. The wave
reaches the start after D passes, the path the goal after about 2D. Four heads read the neighbours; a fifth (mean) sums
every cell's `changed` flag; the FFN turns "none changed" into `done`, and the runner repeats the block until `done = 1`.
It halts exactly one pass after the first pass that changes nothing (asserted on every maze).

**What is proved** (theorems in `maze_rule.tern`, checked when the file is parsed; a false one stops the build): walls
stay empty; a visited cell's distance and pointer never change; distance and pointer are set in the same pass; the path
only grows; fields stay in range; `changed` is 1 exactly when an update is nonzero; `halt` is 1 exactly when nothing
changed. So each open cell changes at most twice, the block reaches a fixed point within 2 x (open cells) passes, and
extra passes change nothing. **What is checked exhaustively**: the compiled FFN against the tern functions, on every
input of each update's cone (the cone is computed from the circuit: the inputs an output depends on), 20,480 +
320,000 + 2,058 inputs, 0 differ. **What is tested**: that the path is a shortest one (every maze, against BFS).

## Results

| set | solved | the dataset's own path | passes to the complete path |
|---|---|---|---|
| Maze-Hard test (30 x 30) | **1,000 / 1,000** | 1,000 / 1,000 | median 225-227, max 261 |
| generated 60 x 60 | **50 / 50** | (generated: any shortest path) | median 249, max 293 |
| generated 100 x 100 | **40 / 40** | (generated: any shortest path) | median 409, max 451 |

The block: 5 heads (54 nonzero trits), 9 FFN layers, 219 operations, 1,105 nonzero trits and 9 integer biases: 1,168
weights, all trits but the biases. The paper's maze transformer has 19,936 weights (its smallest 928): dense real-valued
matrices, one attention layer and a two-layer MLP, against our nonzero trits in sparse layers, one attention layer and
9 thin ReGLU layers. Generated mazes: random walls (3 / 10), start and goal at the ends of a longest shortest path.

## Minimum circuits (`minsearch.tern`)

For the rule's small pieces, the smallest circuit by exhaustive search, each checked on its whole domain:
- **class A**: one hidden layer of units `(a . x + beta) relu(c . x + gamma)`, a, c trits, biases -4..4 (or from the domain:
  `max(4, min(max |input| + 1, 16))`), a trit linear output; iterative deepening on the units, units deduplicated by
  their values on the domain and hashed linearly (`h(r - s u) = h(r) - s h(u)`).
- **class A'**: the same units, any integer linear output: hashing with functionals orthogonal (mod P) to span{1, x}
  makes a unit's hash its class modulo linear functions; linear units drop; k = 3 is a loop over unit pairs.
- **two layers** (bounded): one first-layer unit v, up to two second-layer units over (x, v).
- **CEGIS**: search on a sample, check on the whole domain or **prove** with tern's prover (a theorem `cand(x) == f(x)`
  through `tparse.parse_with` and `prove.check_program`), add the counterexample.

| piece | lowered | minimum |
|---|---|---|
| `link(npath, np, b)` per head b = 4, 3, 2, 1 | 9 units, 2 layers, ~34 trits | 1, 1, 2, 1 units, 1 layer |
| `next_d` | 9 / 2 / 40 | 1 unit |
| `halt` (n >= 0) | 5 / 2 / 17 | 1 unit, relu(1 - n), proved for all n >= 0 |
| `changed` | 13 / 2 / 58 | >= 4 units in one layer (none with <= 3: 22,190 units, k = 3 in 113 s); 7 in two layers |
| `next_b`, `last_b` (search rule, -8..8) | | none in one layer with biases -4..4; 1 unit with -9..9; 2 units in two layers with -4..4 |

`minimize(spec)` returns the circuit as tern source with `reglu` and its certificate, cached in `build/minimize-*.txt`;
`maze_variants ... min` builds the maze block with the pieces as compiler overrides (a piece with no circuit keeps its
lowering):

| maze block | units | layers | weights |
|---|---|---|---|
| as built now | 219 | 9 | **1,168** |
| hash-consing (`lw_set_cse`) | 179 | 9 | 965 |
| minimum pieces, automatic (`minimize`) | 156 | 8 | 928 |
| both | 116 | 8 | **725** |
| hand-assembled minimum pieces (`maze_rule_min.tern`, `changed` from two `nz` layers) + hash-consing | 106 | 8 | 691 |

Every variant: 0 differ on the exhaustive check. `maze_rule_min.tern` proves all 20 theorems for its pieces: each piece
equals the original on its domain, and the original rule's 13 theorems hold again (`changed_cell` on the deltas' ranges:
outside them the minimum `changed` differs, and the prover finds the counterexample at dp = INT_MAX). The main block is
unchanged.

## The search as a looped block, run on itself

`search_rule.tern` is one pass of the brute-force search for a one-unit circuit, per (candidate, domain point) token:
a mismatch flag, a per-candidate hit from a group head, a halt head over the batch, and an odometer that steps the
output's sign and linear part (three passes per setting; s = 0 first, so circuits without a unit come first; a
collecting mode keeps every setting's hits for the fewest-trit tie-break). Its small pieces (odometer steps, carries,
flags) are named functions. `search_block self` compiles it, searches each piece with that block, writes the smaller
ones back into its source and rebuilds, until nothing shrinks; proven minima and "no circuit in the class" are recorded
and skipped, and the last round searches a known target again on the improved block (the same circuit).

- round 1: **1,072 -> 842 weights** (next_ph, next_trit, last_trit, next_s, last_s, no_miss, any_hit to one unit each;
  next_b, last_b have none with biases -4..4); round 2: everything recorded, the check gives the same circuit; fixed point.
- the block agrees with `minsearch.tern` on the maze pieces (link heads 1 / 1 / none / 1 unit, next_d, halt).
- cost: 500-1,700 passes per search at 13-274 ms per pass (65,610 tokens for two inputs), against about 2 s for all of
  them in `minsearch.tern`. It is the same enumeration as passes; the point is the self-application, not speed.

## Rules from traces (`trace_rule.tern`)

Plain breadth-first search from the goal (distances, parents, the path from the start), traced as a synchronous
per-cell process: a cell is visited once t reaches its distance, then holds its distance code and its pointer; the
i-th path cell joins at pass D + 1 + i. From 40 generated 15 x 15 mazes the (cell, neighbours) -> next state pairs
(667,350) form a table. It is a function (0 conflicts) with the distance as 1 + d mod m for m = 1, 2, 3, 4 and in full;
with mod 3 it agrees with `maze_rule.tern` on all 5,013 distinct inputs. With m = 1 (a visited bit, 2,290 inputs) it is
a rule too: the cell points at its first visited neighbour when it is visited and never compares distances, so the
distance code is not needed. `maze_rule_bit.tern` (next_d = 1; the theorems prove as they are) builds a block of
**1,012 weights** (183 units, 9 layers) that solves 100 / 100 test mazes with the dataset's paths.

## CEGIS and `minimize`

`minsearch_cli cegis`: the class A' search on a sample, the candidate checked on the whole domain or proved by tern's
prover, the counterexample added:

| target | domain | units | verified | rounds / sampled points |
|---|---|---|---|---|
| halt, any_hit, no_miss | n >= 0 | 1 each | proved | 1 / 4 |
| next_d | 0..3 | 1 | all points | 1 / 4 |
| link(npath, np, 4) | 10 points | 1 | all points | 4 / 8 |
| [x == 3] | 0..1000 | 2 | all 1,001 points | 3 / 6 |
| halt | n >= -5 | 2 | proved, after the prover's counterexamples -1, -2 | 3 / 6 |

**Speed of the CPU search** (changed at k = 3, the whole sweep of 22,190 units, a loaded 4-core machine): 109 s as
written; 58 s with an allocation-free inner loop (each step had allocated a list and a tuple, which serializes threads
on the allocator); 25 s on 4 tasks (`minsearch_cli par 4`).

## The prover

Building these found gaps in tern's prover (`tern/std/prove.tern`, LANGUAGE.md section 34), now closed: a comparison of
`c v + k` with a constant bounds v when v's interval keeps it from wrapping; variables fixed to one value are
substituted into the other facts; a fact whose sides' integer ranges over the variables' intervals cannot satisfy it
drops the path (`x * x + 1 <= 0` with x in -4..4); the point-by-point check skips points where a fact about those
variables is false.

## Limits and not built

- The FFN is 9 thin layers per pass, not one MLP; the readout (a cell's character) and the fixed-point detection are
  the runner's; the shortest-path property is tested, not proved.
- Minimum circuits are minimum within a class (one hidden layer, biases in a range; or the bounded two-layer class),
  certified by exhaustive enumeration. No SAT backend; `changed`'s minimum (4..7 units) is open: k = 4 in one layer
  would need ~10^9 pair sums.
- No joint minimization of the whole rule (its 19 inputs span ~4 x 10^8 points); hash-consing gives the sharing
  between outputs. No SAT backend: optimality is certified by exhaustive enumeration within each class, which is
  what bounds the classes; bit-packed vectors and GPU checking are not built either.
- The search block runs the same exponential enumeration as the CPU search, as passes.
