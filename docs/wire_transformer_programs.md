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
  count heads stay hard (selector width has no soft form). Soft models are decompiled exactly by
  `tprog_soft.tern` (section [Soft attention](#soft-attention-decompiling-it-exactly)).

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
| reverse (soft) | 100% | 100% | 32 → 6 | 25 lines (harden) | 1024 / 1024 | 116 s |
| nsum (soft) | 100% | 100% | 122 → 13 | 19 lines (function of inputs) | 1215 / 1215 | 283 s |

Sort over three seeds (min): 83%, 86% and 95% of all positions; with the readout restricted to
the last layer (`last`): 75%, 80%, 79%. No run found the RASP sort (below).

Commands (each run is deterministic):

```
uv run python -m tern examples/wire/tprog_run.tern reverse min 1000 3 10000 3.0 100 1   # also hist, nsum
uv run python -m tern examples/wire/tprog_run.tern sort min 1000 2 8000 3.0 300 8      # seeds 100, 200, 300
uv run python -m tern examples/wire/tprog_run.tern reverse full 300 3 6000 3.0 100 1   # also hist, nsum
uv run python -m tern examples/wire/tprog_run.tern reverse soft 1000 3 10000 3.0 100 1 # also nsum, max, mode, dup
uv run python -m tern examples/wire/tprog_soft_run.tern nsum_soft max_soft           # decompile soft models again
uv run python -m tern examples/wire/tprog_soft_verify.tern                            # every soft candidate program
uv run python -m tern examples/wire/tprog_run.tern TASK --emit [NAME]                  # decompile a saved model again
uv run python -m tern examples/wire/tprog_verify.tern                                 # fidelity and accuracy of every program
```

`tprog_verify.tern` (fidelity: program = model; accuracy: program = task; a soft model's program is
the one `tprog_soft.tern` chose, below; nsum_soft's hardened program had fidelity 405 / 1215):

```
reverse: fidelity 1024 / 1024, accuracy 1024 / 1024 positions, 256 / 256 sequences
hist: fidelity 1024 / 1024, accuracy 1024 / 1024 positions, 256 / 256 sequences
sort: fidelity 1440 / 1440, accuracy 1368 / 1440 positions, 312 / 360 sequences
nsum: fidelity 1215 / 1215, accuracy 1215 / 1215 positions, 243 / 243 sequences
reverse_full: fidelity 1024 / 1024, accuracy 1024 / 1024 positions, 256 / 256 sequences
hist_full: fidelity 1024 / 1024, accuracy 1020 / 1024 positions, 255 / 256 sequences
nsum_full: fidelity 1215 / 1215, accuracy 580 / 1215 positions, 1 / 243 sequences
reverse_soft: fidelity 1024 / 1024, accuracy 1024 / 1024 positions, 256 / 256 sequences
nsum_soft: fidelity 1215 / 1215, accuracy 1215 / 1215 positions, 243 / 243 sequences
nsum_soft_s200: fidelity 1215 / 1215, accuracy 1215 / 1215 positions, 243 / 243 sequences
nsub_soft: fidelity 1215 / 1215, accuracy 1215 / 1215 positions, 243 / 243 sequences
max_soft: fidelity 1215 / 1215, accuracy 1210 / 1215 positions, 242 / 243 sequences
dup_soft: fidelity 1024 / 1024, accuracy 1024 / 1024 positions, 256 / 256 sequences
mode_soft: fidelity 1215 / 1215, accuracy 1125 / 1215 positions, 183 / 243 sequences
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
  from it. Hardening loses that; the soft decompiler below reads the head, MLP and readout as one
  block over the tokens the head weights and gets `(tok[q] + tok[q - 1]) mod 3` back, exactly.
  Hard attention is still what makes every variable a small integer and every table finite: a soft
  head becomes exact code only by enumerating its weights on every input (or by transcribing the
  softmax).
- **Size**: pruning removes 60-90% of the trained trits (dead heads, MLP units, noise). The
  programs are 25-41 lines, most of it the loops of the heads; the information is in one rule
  per head and one formula (or table) for the readout. A score table with no rule costs a table
  literal (`score0 = [[...], ...]`) and an argmax loop; a readout with no formula a table indexed
  in radix d (up to d^k entries for k variables).

## Soft attention: decompiling it exactly

Hardening a softmax head to argmax is exact only when the model never uses the mixture: right for
reverse_soft, wrong on 2/3 of the positions of nsum_soft. `tprog_soft.tern` decompiles a soft model
**exactly** by producing one candidate program per strategy and choosing among them by a fixed rule.
It handles the soft models of `task_arch`: one soft copy head (layer 1, reading tok / pos), the
readout, an optional MLP.

### Strategies

Each candidate is a whole program (`fn program(tok: list[int]) -> list[int]`) for the head together
with what reads it. `Soft.alpha`, the head's integer weights (units of 1/256, as the forward pass floors
them), is enumerated on **every** input of the task, and so are the model's predictions.

1. **harden**: the head as hard attention (first maximal score), then the pipeline above (prune, a
   score rule, the readout as a formula or a table: cvk's cheaper one). The hard program.
2. **fixed blend**: the weights are the same on every input for one of three keys: the key's offset
   from the query (`blend0[o]`, for key `q + o mod n`), the (query position, key position) pair
   (`blend0[q][k]`), or the (query value, key position) pair (`blend0[tok[q]][k]`: a case split on
   the query's content). The mix is then written with those integer weights, e.g.
   `copy0[q] = 106 * (tok[q] + tok[q - 1]) + 14 * (tok[q + 1] + tok[q - 2] + tok[q + 2])` (one-hot
   tok, units of 1/256), and the readout and MLP are transcribed (their trits as data, integer code
   identical to the forward pass). Not applicable when the weights depend on the keys' content.
3. **function of the influencing inputs**: the head, MLP and readout as one block. The candidate
   inputs are tok at every key offset that gets a nonzero weight on some input (plus offset 0 when the
   query or the MLP reads tok) and pos; the block's output is tabulated over the fewest of them that
   determine it (subsets by size, radix tables of at most `MAX_TABLE` = 50000 entries), and the table
   is matched against tprog_emit's formula library with any number of exceptions (cvk's
   `best_formula`); the cheaper of formula and table is kept.
4. **transcription**: the integer softmax itself: the score table, `iexp` of the scores minus their
   maximum, the floored normalization to 1/256, the mix, then the transcribed readout and MLP. Always
   exact: it is the forward pass written out.

### The decision rule

A candidate is **admissible** only if its program gives the model's prediction at every position of
every input of the task. Among the admissible candidates the one with the lowest **cost = spec bits +
data bits** is chosen; a tie (within 1e-9 bits) goes to the earlier of harden < fixed blend < function
< transcription. The bits are the cvk measures ([code_vs_knowledge.md](code_vs_knowledge.md): the
program as choices within a skeleton every program of its kind shares, plus its tables), with each
strategy's skeleton and the new kinds of data:

| strategy | spec bits | data bits |
|---|---|---|
| every one | 2 (which strategy) | |
| harden | cvk `spec_bits`: the variable choices, the head's rule out of the library, the readout's variables and formula | cvk `measure`: score table trits (no rule) log2 3 each, table entries log2 C, exceptions log2 K + log2 C |
| fixed blend | the variable choices + log2 3 (which form) + 1 per readout block and MLP unit (live or not) | the D distinct weights log2 257 each + log2 D per weight entry; every transcribed trit log2 3 |
| function | 1 per possible input (pos, tok at each of the N offsets) + the formula out of the library (as cvk) | as cvk's readout: table entries log2 C, or exceptions log2 K + log2 C |
| transcription | the variable choices + 1 per readout block and MLP unit | the score table and every transcribed trit, log2 3 each (dense, as cvk charges a score table) |

Admissibility is decided in the decompiler (each strategy's predictions, computed independently of the
soft forward pass where it can be: the blend from its weight table, the function from its formula),
and checked by **running every emitted program**: `tprog_soft_verify.tern` runs each candidate of
`tprog_progs/soft/` against its model, `tprog_verify.tern` the chosen one (`tprog_progs/TAG.tern`), and
the tests run the hand-built cases' programs from a temporary directory. A candidate with full fidelity
is exactly an admissible one, on every model below. The text measure (6 bits per code token + data) is
reported too, but does not choose: it charges every program's loops, which the spec measure treats
as the shared skeleton, as the model's forward pass is not charged to the model.

### Results

The two committed soft models and five new ones, trained with `tprog_run.tern TASK soft 1000 3 10000
3.0 SEED 1` (seed 100, except nsub 300 and nsum_soft_s200 200; 150-320 s each). New tasks (V = 3,
N = 5 except dup: V = 4, N = 4): `max` (every output the largest token), `mode` (the most frequent
token, ties the smallest), `dup` (1 when x[i] occurs elsewhere), `nsub` (`(x[i] - x[i-1]) mod 3`).
max and mode have no MLP, dup and nsub a 4-unit one. Accuracy is the model's on all inputs; the
chosen program's **fidelity is 100% on every model**, and every admissible candidate's too.

| model | accuracy | harden | blend | function | transcription | chosen |
|---|---|---|---|---|---|---|
| reverse_soft | 100% | **16.7** (rule, formula) | 81.3 (rows by query position, 3 weights) | 141.0 (table, 64 entries over tok[q - 1], tok[q + 1], pos) | 55.7 (32 trits) | harden |
| max_soft | 99.6% | **19.1** (rule `tok[k] == 2`, formula + 1 exc) | n/a (content-dependent weights) | 318.9 (formula + 32 exc over 5 tokens) | 33.5 (18 trits) | harden |
| dup_soft | 100% | inadmissible (664 / 1024) | **160.7** (by offset, 1 weight: 64) | 268.7 (table, 256 entries over 4 tokens) | 176.4 (104 trits) | blend |
| nsum_soft | 100% | inadmissible (405 / 1215) | 156.2 (by offset, 2 weights) | **13.0** (formula over tok[q], tok[q - 1]) | 173.3 (102 trits) | function |
| nsum_soft_s200 | 100% | inadmissible (405 / 1215) | 129.3 (by offset, 2 weights) | **13.0** (formula over tok[q], tok[q - 1]) | 146.3 (85 trits) | function |
| nsub_soft | 100% | 20.2 (rule, formula) | 156.2 (by offset, 2 weights) | **13.0** (formula over tok[q], tok[q - 1]) | 173.3 (102 trits) | function |
| mode_soft | 92.6% | inadmissible (855 / 1215) | n/a (content-dependent weights) | 399.7 (table, 243 entries over 5 tokens) | **33.5** (18 trits) | transcription |

Costs in bits (spec + data); `tprog_soft_run.tern` prints the full report (applicable, admissible,
form, spec, data, cost, text bits). What each model is:

- **harden** wins when argmax keeps every prediction and the hard program is short: reverse_soft
  (`pos[k] == 3 - pos[q]`, its function table would cost 128 bits), and max_soft, a content-keyed
  head (`tok[k] == 2`; the model is the heuristic "2 if a 2 occurs, else 1", wrong on the all-zero
  input).
- **fixed blend**: dup_soft attends uniformly (its score table is constant), so its mix is the
  token histogram (64/256 per occurrence), and the MLP reads it with the query's own token. The blend
  (8 bits of weights) beats transcribing the 16-trit score table that makes it, and no smaller table
  than the 256 inputs determines dup.
- **function**: nsum_soft and nsum_soft_s200 decode the sum from the soft mix (hardening agrees on a
  third of the positions); the block over the tokens the head weights is exactly
  `(tok[q] + tok[q - 1]) mod 3`, 0 data bits. nsub_soft also hardens exactly, but its formula is
  cheaper than the hard program (no head rule to pay for).
- **transcription**: mode_soft's head scores `tok[k] <= tok[q]` (`score0 = [[1, 0, 0], [1, 1, 0],
  [1, 1, 1]]`), weights that follow the content; argmax copies something else, a blend does not
  exist, and its output needs a table over all five tokens (385 bits): the 18 trits of the softmax
  and readout are the shortest exact description.

The emitted programs (bodies; the full files in `tprog_progs/`). **nsum_soft** (function):

```
    # layer 1 soft copy head, MLP and readout as one block: on every input, the output is a function of
    # tok[q], tok[q - 1] (of the tokens at the key offsets the head ever weights, and the position)
    # block: out = fmod(tok[q] + tok[q - 1], 3)
    let out: list[int] = []
    for q in 0..n { push(out, fmod(tok[q] + tok[fmod(q - 1, n)], 3)) }
```

**dup_soft** (fixed blend, the MLP transcribed):

```
    #   copy0[q] = 64 * (tok[q] + tok[q - 1] + tok[q + 1] + tok[q + 2])
    let blend0 = [64, 64, 64, 64]          # the weight of key fmod(q + o, n), o = 0..n-1
    let copy0: list[list[int]] = []
    for q in 0..n {
        let mix = [0, 0, 0, 0]
        for o in 0..n {
            let k = fmod(q + o, n)
            mix[tok[k]] = mix[tok[k]] + blend0[o]
        }
        push(copy0, mix)
    }
    let trits_ro2 = [[0, 0, 0, -1], [1, 1, 1, 0]]
    # MLP units: (trits_l . x) * relu(trits_g . x) / 256, x = [tok values, copy0 values, 256]
    let trits_l = [[0, 0, 0, 0, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, -1], [0, 0, 0, 0, 0, 0, 0, 0, 1]]
    let trits_g = [[0, 0, 0, 1, 1, 1, 1, -1, -1], [0, 1, 0, 0, 1, -1, 1, 1, -1], [0, 0, 1, 0, 1, 1, -1, 1, -1], [1, 0, 0, 0, -1, 1, 1, 1, -1]]
    let trits_o = [[1, 1, -1, 1], [-1, -1, 1, -1]]
    let out: list[int] = []
    for q in 0..n {
        let z = [0, 0]
        for c in 0..2 {
            z[c] = z[c] + dot(trits_ro2[c], copy0[q])
        }
        let x = concat(concat(hot(tok[q], 4), copy0[q]), [256])
        for u in 0..len(trits_l) {
            let h = fdiv(dot(trits_l[u], x) * max(dot(trits_g[u], x), 0), 256)
            for c in 0..2 { z[c] = z[c] + trits_o[c][u] * h }
        }
        let y = 0
        for c in 1..2 {
            if z[c] > z[y] { y = c }
        }
        push(out, y)
    }
```

**mode_soft** (transcription; the readout loop as in dup_soft):

```
    let score0 = [[1, 0, 0], [1, 1, 0], [1, 1, 1]]
    let copy0: list[list[int]] = []
    for q in 0..n {
        let s: list[int] = []
        for k in 0..n { push(s, score0[tok[q]][tok[k]]) }
        let top = s[0]
        for k in 1..n { top = max(top, s[k]) }
        let arg: list[int] = []
        for k in 0..n { push(arg, (s[k] - top) * 65536) }
        let e = to_ints(iexp(tensor(arg, "int64")))
        let tot = 0
        for k in 0..n { tot = tot + e[k] }
        let mix = [0, 0, 0]
        for k in 0..n { mix[tok[k]] = mix[tok[k]] + fdiv(e[k] * 256, tot) }
        push(copy0, mix)
    }
    let trits_ro2 = [[1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
```

**max_soft** (harden): the copy head `tok[k] == 2`, the readout `out = 1, except copy0[q] == 2 → 2`.
**nsub_soft** (function): `out = fmod(tok[q] - tok[fmod(q - 1, n)], 3)`.

Hand-built cases (`tprog_soft_cases.tern`, V = N = 4, identity readout) pin each choice down in the
tests: a head with 182/256 on key 3 - q (harden), the same on key q - 1 (function: `out = tok[q - 1]`,
11.4 bits against the admissible hard program's 16.7), all scores 0 (blend: the most frequent token), scores
by the key's token `[-1, 0, 0, 1]` (transcription: a content-weighted vote).

### Limits

- **Enumeration**: admissibility and blend detection run over every input; the function strategy
  tabulates over up to 1 + N variables, d^k table entries for k of them (k = 6, d = 6: 46656) and up to
  V^N seen combinations. Exponential in the number of influencing inputs and in V: beyond the
  `MAX_TABLE` cap (or a sampled domain) the strategy is not applicable, and on a sample nothing is
  verified exactly.
- **One soft head**: the strategies are per model with one soft copy head in layer 1 reading tok / pos.
  Several soft heads would need the product of the per-head choices (a blend or transcription per head,
  the function over all of them), and a layer-2 head reading a mix is not a categorical query.
- **The blend forms are three**: weights by offset, by (query, key) position, or by (query value, key
  position). Content-dependent weights with few distinct patterns (e.g. per equality pattern of the keys)
  would need a case split on those patterns, which is not implemented; such heads fall to transcription.
- **The readout and MLP downstream of a blend are transcribed**, not decompiled: decompiling them over
  the blend's finitely many mix values is what the function strategy does, over the inputs instead.
- **The costs are choices**: dense trits, log2 257 per distinct weight, a liveness bit per block.
  Close cases depend on them: blend vs transcription on dup_soft is 160.7 vs 176.4 bits, and charging
  trits sparsely (zeros free) or every blend weight in full would flip it. The spec measure leaves
  each strategy's loops out (by the text measure the function strategy would win on every model here:
  its programs have no head loop).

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

How many heads of a real model fit these strategies is measured by the [head survey](head_survey.md)
(`python -m lens.head_survey`): over sampled text, each head of a trained integer model gets its best rule and that
rule's fidelity, how well a fixed blend by distance fits it, and an estimate of the number of key-token classes it
needs. It then classifies the head as rule (harden), fixed blend, content (function of the inputs) or opaque
(transcription). These numbers are statistics on samples, not verification.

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
| `examples/wire/tprog_soft.tern` | soft attention, decompiled exactly: the four strategies, their costs, the decision rule |
| `examples/wire/tprog_soft_run.tern` | decompile soft models (every candidate + the chosen program), `--check`, `--cases` |
| `examples/wire/tprog_soft_cases.tern` | hand-built soft models with a known best strategy |
| `examples/wire/tprog_soft_verify.tern` | run every candidate program (`tprog_progs/soft/`) against its model |
| `examples/wire/tprog_models/*.txt`, `tprog_progs/*.tern` | the trained trits and their programs (`tprog_progs/soft/TAG_STRATEGY.tern`: every soft candidate) |
| `examples/wire/test_tprog.tern`, `tests/test_tprog.py` | tests: forward pass on hand-built models, decompiler, programs = models |
| `examples/wire/test_tprog_soft.tern`, `tests/test_tprog_soft.py` | tests: each strategy and the choice on hand-built models, the emitted programs run against their models |
