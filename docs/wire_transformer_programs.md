# Ternary transformer programs: train a trit transformer, read it back as code

`examples/wire/tprog*.tern` trains tiny transformers whose weights are trits and whose
activations are integers, constrained so that the trained model converts **exactly** into a short
tern program. It is the idea of "Learning Transformer Programs" (Friedman et al., 2023: LTP) and of
RASP / Tracr, in the setting of this repository: [wire](wire.md) compiles programs into trit
ReGLU nets, `examples/wire/decompile.tern` (the wire-decompile branch) reads such nets back, and this page trains the
nets instead of compiling them, then reads them back.

## Model

The residual stream is a set of **categorical variables**, one integer per position each, stored
as one-hot blocks:

| variable | values | made by |
|---|---|---|
| `tok` | 0..V-1 | the input |
| `pos` | 0..N-1 | the position |
| `copyH` | 0..V-1 | copy head H |
| `countH` | 0..N | count head H |

An **attention head** reads one query variable q and one key variable k (a discrete choice made in
training, as in LTP). Its score of key j for query i is

    score(i, j) = onehot(q_i) · P · onehot(k_j)      P: a trit matrix

so the score of a (query value, key value) pair is the trit `P[q][k]`: P is the query projection
(the key projection is the identity on the one-hot). Attention is **hard**:

- a *copy head* attends to the first key with the maximal score and copies its `tok`;
- a *count head* outputs how many keys have the maximal score (RASP's selector width: sum
  aggregation of the value 1 over the hard-attention set).

The **MLP** is H ReGLU units over two chosen variables a, b:
`u = (Wl·[onehot(a), onehot(b), 1]) * relu(Wg·[onehot(a), onehot(b), 1])`, Wl, Wg trits.
The **readout** is `logits = Σ_heads W_v·onehot(v) + Wo·u` with trit W, and the prediction is the
first maximal logit. The readout reads the heads and the MLP, not `tok` / `pos` directly: with
that shortcut open the search settled in local optima that read the answer off `tok` and `pos`
(sort: 73-77% with a readout table over tok, pos and the heads; hist: 2 held-out errors in
readout cells keyed by (tok, pos)).

Everything is exact integer arithmetic on tensors (`tprog.tern`: `variables`, `logits`); every
weight is -1, 0 or +1. Architectures (`tprog.task_arch`):

- **min**: the heads the task needs, as LTP and RASP fix them per task: reverse one copy head;
  hist one count head; sort a count head then (layer 2) a copy head; nsum one copy head and a
  4-unit MLP.
- **full**: the same for every task: layer 1 a copy head and a count head, layer 2 a copy head,
  a 4-unit MLP.
- **soft** (the less constrained comparison): min with **softmax** attention in the copy heads,
  weights `softmax(score)` from the integer exponential `iexp` (docs/integer_spec.md), copied
  `tok` vectors mixed with those weights (the variables become distributions in units of 1/256);
  count heads stay hard (selector width has no soft form).

## Training: a flip search on trits

Hard attention and argmax have no gradient, so the project's latent-free trit update
([integer_update.md](integer_update.md)), which consumes a gradient, does not apply as is. The
documented simplification is a **flip search**: propose a change of the trits, keep it when the
integer loss on the training set does not grow (simulated annealing: a growth Δ is kept with
probability exp(-Δ/T), T falling linearly from 3 to 0). Proposals:

- one or two trits of one part (a head's score table, a readout block, the MLP) set to another
  trit, inside the variables' domains;
- half of the time a *structured* change of the shapes a lookup-table program uses: a score-table
  row becomes one-hot or a prefix / suffix of +1s (a query value selects one key value, or a
  range), a readout column one-hot (a value votes for one class), an MLP unit an AND detector of one
  (a, b) pair voting for one class.

The loss is the multiclass hinge **summed** over the wrong classes (Weston-Watkins),
`Σ max(0, 1 + z_c - z_y)`: with the max-over-classes hinge every single trit change from the
all-zero model makes the loss worse (no readout trit helps before a head is right, no head helps
before the readout reads it); the summed form gives each trit a signal near zero.

The variable choices (which q, k each head reads, the MLP's a, b) are **enumerated** (LTP samples
them with Gumbel-softmax; here there are few): each assignment gets a short search (`probe`
proposals) from zero weights, the best `keep` continue for `steps` more, each step offering the
best of `bestof` proposals. The full architecture has 3840 assignments: a random sample of 48.

Training uses half of the task's inputs (a fixed shuffle); the other half is held out.

## Decompiling

`tprog_emit.tern` turns a trained model into a program. The input space of each task is finite
(at most 360 sequences), so every simplification below is checked on **every** input: the
program and the model agree everywhere, which `tprog_verify.tern` then confirms by running the
emitted programs.

1. **Prune**: zero each trit whose removal changes no prediction.
2. **Readout**: find the fewest variables the predictions are a function of (subsets by size)
   and tabulate the class for each combination of their values. Heads that the readout does not
   need (directly or through another head) are dead code and disappear.
3. **Heads**: replace each live head's score table by the first rule of a small library that
   keeps every prediction: `true`, `k == q + c`, `k == c - q`, `k == (q + c) mod n`, `k == c`,
   `k <= q + c`, `k >= q + c`, `k != q` (rule → score 1, else 0). A head with no rule keeps its
   trained table, emitted as a list literal with the argmax loop.
4. **Readout formula**: match the table against `v + c`, `c - v`, `(a + b) mod C`, `(a - b) mod C`
   over subsets of the variables, allowing up to 4 exceptions (emitted as `if` lines); else a
   lookup table.
5. **Emit** `fn program(tok: list[int]) -> list[int]`: one loop per head, the readout, and (when
   the MLP is live) its trit units as comments. `tprog_run.tern` also prints the MLP with the
   readout of its inputs through `decompile.tern`'s `dc_decompile` (the ReGLU decompiler of the
   wire-decompile branch), built as a wire circuit (one-hot bits by `w_eq`, units by `w_reglu`).

## Tasks

Four RASP-style tasks, each on its whole finite input space (training on a fixed half):

| task | V | N | inputs | output at position i | min architecture |
|---|---|---|---|---|---|
| reverse | 4 | 4 | 256 | `x[N-1-i]` | 1 copy head |
| hist | 4 | 4 | 256 | how many times `x[i]` occurs (1..4) | 1 count head |
| nsum | 3 | 5 | 243 | `(x[i] + x[i-1 mod N]) mod 3` (cyclic neighbour sum) | 1 copy head, MLP (4 units) |
| sort | 6 | 4 | 360 (distinct tokens) | the i-th smallest token | count head, then copy head |

## Results

Accuracy is per position (sequences entirely right in brackets); training half / held-out half.
*Fidelity* is the emitted program against the trained model on every input, run by
`tprog_verify.tern`. Times are the tern interpreter on a shared 4-core x86 machine.

| model | train | held out | trits trained → pruned | program | fidelity | training |
|---|---|---|---|---|---|---|
| reverse (min) | 100% (128/128) | 100% (128/128) | 19 → 7 | 25 lines | 1024 / 1024 | 45 s |
| hist (min) | 100% (128/128) | 100% (128/128) | 25 → 16 | 27 lines | 1024 / 1024 | 48 s |
| nsum (min) | 100% (121/121) | 100% (122/122) | 83 → 31 | 39 lines | 1215 / 1215 | 621 s |
| sort (min, seed 300 of 3) | 95.1% (156/180) | 94.9% (156/180) | 79 → 55 | 36 lines | 1440 / 1440 | 815 s |
| reverse (full) | 100% | 100% | 90 → 11 | 31 lines | 1024 / 1024 | 147 s |
| hist (full) | 100% | 99.2% (127/128) | 73 → 17 | 26 lines | 1024 / 1024 | 412 s |
| nsum (full) | 49% | 46% | 83 → 23 | 41 lines (tables) | 1215 / 1215 | 323 s |
| reverse (soft) | 100% | 100% | 32 → 6 | 25 lines | 1024 / 1024 | 116 s |
| nsum (soft) | 100% | 100% | 122 → 13 | 34 lines | **405 / 1215** | 283 s |

Sort over three seeds (min): 83%, 86% and 95% of all positions; with the readout restricted to
the last layer (`last`): 75%, 80%, 79%. No run found the RASP sort (below).

Commands (each run is deterministic):

```
uv run python -m tern examples/wire/tprog_run.tern reverse min 1000 3 10000 3.0 100 1   # also hist, nsum
uv run python -m tern examples/wire/tprog_run.tern sort min 1000 2 8000 3.0 300 8      # seeds 100, 200, 300
uv run python -m tern examples/wire/tprog_run.tern reverse full 300 3 6000 3.0 100 1   # also hist, nsum
uv run python -m tern examples/wire/tprog_run.tern reverse soft 1000 3 10000 3.0 100 1 # also nsum
uv run python -m tern examples/wire/tprog_run.tern TASK --emit [NAME]                  # decompile a saved model again
uv run python -m tern examples/wire/tprog_verify.tern                                 # fidelity and accuracy of every program
```

`tprog_verify.tern` (fidelity: program = model; accuracy: program = task; a soft model's program
is its hardened version, so its fidelity is the agreement of hard and soft attention):

```
reverse: fidelity 1024 / 1024, accuracy 1024 / 1024 positions, 256 / 256 sequences
hist: fidelity 1024 / 1024, accuracy 1024 / 1024 positions, 256 / 256 sequences
sort: fidelity 1440 / 1440, accuracy 1368 / 1440 positions, 312 / 360 sequences
nsum: fidelity 1215 / 1215, accuracy 1215 / 1215 positions, 243 / 243 sequences
reverse_full: fidelity 1024 / 1024, accuracy 1024 / 1024 positions, 256 / 256 sequences
hist_full: fidelity 1024 / 1024, accuracy 1020 / 1024 positions, 255 / 256 sequences
nsum_full: fidelity 1215 / 1215, accuracy 580 / 1215 positions, 1 / 243 sequences
reverse_soft: fidelity 1024 / 1024, accuracy 1024 / 1024 positions, 256 / 256 sequences
nsum_soft: fidelity 405 / 1215, accuracy 405 / 1215 positions, 3 / 243 sequences
```

## The emitted programs

Every program below is generated (`examples/wire/tprog_progs/`) and checked against its model on
every input. **reverse**: the head's score table became the rule `k == 3 - q`:

```
    # layer 1 copy head: each query copies tok from the first key with pos[k] == 3 - pos[q]
    let copy0: list[int] = []
    for q in 0..n {
        let j = 0
        for k in 0..n {
            if pos[k] == 3 - pos[q] {
                j = k
                break
            }
        }
        push(copy0, tok[j])
    }
    # readout: out = copy0[q]
```

**hist** learned a different program than the one a person would write: it counts the keys whose
token *differs* and subtracts. When every token is the same no key matches, every score ties, the
width is n (the fallback, `c = n`) and the readout has one exception for that case:

```
    # layer 1 count head: each query counts the keys with tok[k] != tok[q]
    let count0: list[int] = []
    for q in 0..n {
        let c = 0
        for k in 0..n {
            if tok[k] != tok[q] { c = c + 1 }
        }
        if c == 0 { c = n }          # no key matches: every score ties
        push(count0, c)
    }
    # readout: out = 4 - count0[q], except at 1 combination of its variables
    let out: list[int] = []
    for q in 0..n {
        let y = 4 - count0[q]
        if count0[q] == 4 { y = 4 }
        push(out, y)
    }
```

The full architecture's hist model is the textbook one, `tok[k] == tok[q]` and `out = count1`,
with its one error as an exception (`if tok[q] == 2 & count1[q] == 4 { y = 3 }`: the all-2
sequence, which was in the held-out half).

**nsum**, the whole program (`tprog_progs/nsum.tern`): the head found the cyclic predecessor, the
MLP and readout together are `(tok + copy0) mod 3`, and the trit units are kept as comments:

```
fn fmod(x: int, m: int) -> int {
    let r = x % m
    if r < 0 { r = r + m }
    return r
}

fn program(tok: list[int]) -> list[int] {
    let n = len(tok)
    let pos: list[int] = []
    for i in 0..n { push(pos, i) }
    # layer 1 copy head: each query copies tok from the first key with pos[k] == fmod(pos[q] + 4, 5)
    let copy0: list[int] = []
    for q in 0..n {
        let j = 0
        for k in 0..n {
            if pos[k] == fmod(pos[q] + 4, 5) {
                j = k
                break
            }
        }
        push(copy0, tok[j])
    }
    # readout: out = fmod(tok[q] + copy0[q], 3)
    # the trit weights behind it: 4 ReGLU units and the readout (class = the first top logit)
    #   u0 = (1) * relu([tok == 1] + [copy0 == 1] - 1)
    #   u1 = (-[tok == 1] - [tok == 2] - [copy0 == 1] + [copy0 == 2]) * relu(-[tok == 1] - [tok == 2] + 1)
    #   u2 = ([tok == 2] + 1) * relu([tok == 2] + [copy0 == 0] - 1)
    #   u3 = (-[copy0 == 0] + [copy0 == 2]) * relu(-[tok == 1] + [tok == 2] + [copy0 == 0])
    #   logit[0] = - u2
    #   logit[1] = - u1 + u3 + [copy0 == 0]
    #   logit[2] = + u0 + u1
    let out: list[int] = []
    for q in 0..n { push(out, fmod(tok[q] + copy0[q], 3)) }
    return out
}
```

The same MLP through the ReGLU decompiler (`decompile.tern`, built as a wire circuit with one-hot
bits `w_eq`): exact, the three class logits, but not the formula:

```
fn mlp(tok: int, copy0: int) -> list[int] {
    let v1 = bit(copy0 > 1) - copy0 + 1
    let v2 = tok + 2 * bit(tok <= 1) - 2
    let v3 = copy0 + 2 * bit(copy0 <= 1) - 2
    return [-((match tok > 1 { true => 2, _ => 1 }) * max(v1 + bit(tok > 1) - 1, 0)), v1 + (bit(copy0 > 1) - v1) * max(v1 + bit(tok > 1) - v2, 0) - (v2 + v3 + bit(tok > 1) + bit(copy0 <= 1) - 1) * (v2 + bit(tok > 1) - 1), (v2 + v3 + bit(tok > 1) + bit(copy0 <= 1) - 1) * (v2 + bit(tok > 1) - 1) + bit(v2 + v3 > 1)]
}
```

The lookup over the few discrete values the MLP reads (3 × 3 here) is what makes it readable: the
truth table is matched against `(a + b) mod C`. The ReGLU decompiler works on the units, which
spread the table over overlapping ReLU pieces (u1 alone is a sum of four indicator terms gated by
another three), so its output is a faithful but opaque algebraic form.

**sort** (min, the 95% seed) did not learn the RASP program (count the keys with
`tok[k] <= tok[q]`, then copy the token whose count is `pos + 1`). Both heads key on `tok` with
`pos` queries: position-specific token preferences, and the readout a table over the two heads:

```
    # layer 1 count head: each query counts the keys with the top score in score0[pos[q]][tok[k]]
    let score0 = [[1, -1, -1, 0, 0, 0], [0, 0, 1, 1, 1, 1], [0, -1, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1]]
    let count0: list[int] = []
    for q in 0..n {
        let best = score0[pos[q]][tok[0]]
        for k in 1..n { best = max(best, score0[pos[q]][tok[k]]) }
        let c = 0
        for k in 0..n {
            if score0[pos[q]][tok[k]] == best { c = c + 1 }
        }
        push(count0, c)
    }
    # layer 2 copy head: each query copies tok from the first key with the top score in score1[pos[q]][tok[k]]
    let score1 = [[-1, 0, 0, -1, -1, 0], [0, 1, 0, 0, -1, -1], [0, -1, -1, 1, 0, -1], [-1, -1, -1, -1, 0, 1]]
    let copy1: list[int] = []
    for q in 0..n {
        let j = 0
        for k in 1..n {
            if score1[pos[q]][tok[k]] > score1[pos[q]][tok[j]] { j = k }
        }
        push(copy1, tok[j])
    }
    # readout: a lookup table over (count0[q], copy1[q])
    let table = [-1, -1, -1, -1, -1, -1, 2, 0, 0, 3, 2, 0, 4, 1, 1, 4, 4, 1, 2, 2, 2, 2, -1, 2, 3, 3, 3, 3, 4, 5, -1, -1, -1, -1, -1, -1]
    let out: list[int] = []
    for q in 0..n { push(out, table[count0[q] * 6 + copy1[q]]) }
```

The decompilation is still exact (fidelity 1440 / 1440): it shows that the model is a heuristic,
which accuracy alone does not.

## What the constraints cost

- **Accuracy**: none on these tasks. reverse, hist and nsum reach 100% held out with hard
  attention and trits; the soft variant is not more accurate (100% on reverse and nsum too).
- **Search**: the constraints make the loss piecewise constant in every weight, so training is a
  combinatorial search. One-layer programs train in 1-10 minutes in the interpreter; the
  two-layer sort did not reach its algorithm in three 40-minute seeds, and the full architecture
  (a 3840-way variable choice, sampled) failed nsum (49%), which min solves. The program shape
  (which heads, which layer) is a prior the search needs.
- **Readability of soft attention**: the soft reverse model hardens to the same program
  (agreement 100%), but the soft nsum model, also 100% accurate, agrees with its hard version on
  only 33% of positions: its MLP reads the *mixture* `softmax · onehot(tok)` twice (a = b =
  copy0), which carries both the predecessor's token and the query's own, and decodes the sum
  from it. Nothing of that survives as a discrete program. Hard attention is what makes every
  variable a small integer and every table finite.
- **Size**: pruning removes 60-90% of the trained trits (dead heads, MLP units, noise). The
  programs are 25-41 lines, most of it the loops of the heads; the information is in one rule
  per head and one formula (or table) for the readout. A score table with no rule costs a table
  literal (`score0 = [[...], ...]`) and an argmax loop; a readout with no formula a table indexed
  in radix d (up to d^k entries for k variables).

## Does this scale?

Partly, and the limits are concrete:

- **Exhaustive verification** holds because the input space is tiny (≤ 360 sequences). The
  emitted programs are exact on that space; on a real vocabulary and length they would be checked
  on samples, and rule selection by "same predictions everywhere" becomes statistical.
- **Variables must stay categorical with small domains**: a readout over k variables is a table of
  d^k entries, a head's score a dq × dk table. Real residual streams superpose many features in
  each dimension (the soft nsum model shows the same effect at toy scale): forcing one-hot
  variables costs width, and a trained net does not stay one-hot without the constraint.
- **Training** is the weakest part. Flip search with annealing, structured proposals and
  enumerated variable choices solves one-layer programs and fails a two-layer one. LTP trains its
  discrete choices with Gumbel-softmax and gradients; for trit weights the natural next step is a
  surrogate gradient through the hard selection (straight-through over the score table) fed to
  the project's trit update (`examples/trit_update.tern`), which the flip search replaces here.
- **MLPs** decompile to lookup tables only because they read two small variables; the ReGLU
  decompiler gives exact but unreadable algebra for the same units. A wider MLP over more
  variables would need the table route to give up and the algebraic route to simplify much more.

What carries over: trit weights and integer activations cost nothing in accuracy here, hard
attention over discrete variables turns a trained model into short, exact, verifiable code, and
the decompiled code exposes when a model learned a heuristic (sort) or an unexpected algorithm
(hist) rather than the intended one.

## Files

| file | what |
|---|---|
| `examples/wire/tprog.tern` | model, forward pass (hard and soft), tasks, flip search, pruning, save / load |
| `examples/wire/tprog_emit.tern` | decompiler: liveness, readout tables and formulas, score rules, the program text, the MLP through `decompile.tern` |
| `examples/wire/tprog_run.tern` | train + decompile one task |
| `examples/wire/tprog_verify.tern` | run every emitted program against its model and the task |
| `examples/wire/tprog_models/*.txt`, `tprog_progs/*.tern` | the trained trits and their programs |
| `examples/wire/test_tprog.tern`, `tests/test_tprog.py` | tests: forward pass on hand-built models, decompiler, programs = models |
