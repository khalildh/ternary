# Code vs knowledge: how much of a trained model can be replaced by code?

A model's weights hold information, and decompiling them cannot make it vanish. A model whose
behaviour is an **algorithm** should decompile to short code; a model that stores **knowledge**
(arbitrary facts, token statistics) needs tables of about the size of what it memorized. This page
measures that split on tiny trained models: the trit-weight hard-attention transformers of
[wire_transformer_programs.md](wire_transformer_programs.md) (`examples/wire/tprog*.tern`), trained by
flip search on tasks from pure algorithms to pure memorization, decompiled into tern programs that are
verified exact on every input, and the description length of each program split into CODE and DATA
bits, next to the model's own size.

Files: `examples/wire/cvk.tern` (tasks, decompilation with the cheaper readout, the measures),
`cvk_run.tern` (train + decompile one task), `cvk_report.tern` (the table below), `cvk_verify.tern`
(every program run against its model), `cvk_models/*.txt`, `cvk_progs/*.tern` (trained trits, programs),
`test_cvk.tern` + `tests/test_code_vs_knowledge.py` (tests).

## Tasks

Every task maps a sequence `x` of N tokens in 0..V-1 to an output per position,
`out[i] = F[key(x, i)]`, over its **whole** finite input space (V^N sequences). The tag
`KEY_RULE_vV_nN_eE[_hH]` names it:

| part | values |
|---|---|
| KEY | `self`: x[i]; `prev`: x[i-1 mod N]; `pair`: (x[i-1 mod N], x[i]) (V² keys) |
| RULE (F before exceptions) | `id`: F[k] = k; `neg`: F[k] = V-1-k; `sum`: F[a, b] = (a + b) mod V; `rand`: a uniformly random table |
| E | exceptions: E distinct keys get a random other value (the sets are nested in E) |
| H | MLP width (pair tasks; default V²) |

So `prev_id` (copy the previous token) and `pair_sum` (the neighbour sum) are pure algorithms,
`self_rand` (a key → value fact table of K = V facts) and `pair_rand` (a random function of two
tokens, K = V² entries: a bigram-style table) pure memorization, `prev_rand` an algorithm composed
with a memorized lookup (`out = fact[x[i-1]]`), and `self_neg` / `pair_sum` with E > 0 a rule with
E memorized exceptions. `tprog_TASK` are the committed models of
[wire_transformer_programs.md](wire_transformer_programs.md) (reverse, hist, nsum, sort), measured
as they are.

Architectures (tprog's): `self` / `prev` one copy head, the readout reading it (the variable choices
are enumerated as in tprog); `pair` two copy heads and an H-unit ReGLU MLP, with the choices fixed
(both heads read `pos`, the MLP reads the two heads: the program shape as a prior, like tprog's `min`).
Unlike tprog, every model trains on **all** inputs: the question is the size of what is learned, and a
random fact cannot be inferred from the others. The one change to tprog is `_AR` up to d = 32
(vocabularies to 32).

## Decompiling

`cvk.decompile` is tprog's pipeline (prune every trit no prediction needs; a rule per head from the
rule library; the readout as a table over the fewest variables the predictions depend on) with one
change: the readout is written both as a **table** and as the library **formula with the fewest
exceptions** (tprog stops at 4; here any number), and the cheaper program by `spec + data` bits
(below; a tie keeps the formula) is emitted. `decompile` asserts on every input that the simplified
heads and the chosen readout give the model's predictions, and `cvk_verify.tern` runs every emitted
program against its model on every input: **fidelity is exact for every model below**.

## The measures

All in bits, on the emitted program (`cvk.measure`):

- **DATA**: each entry costs log2 of its alphabet. A readout table entry: log2 C (C classes; entries
  for value combinations that never occur, and the radix padding, are don't-cares, not charged). An
  exception (a sparse table row, `if tok[q] == 3 { y = 5 }`): log2 K (which of the K table entries)
  + log2 C (its value). A head with no rule keeps its score table: dq × dk entries of log2 3.
- **CODE, text**: the program's tokens (lexed by `cvk.tokens`; comments, the data literals and the
  exception lines excluded; the `fmod` helper is library) × log2 64 = 6 bits. 64 bounds the token
  alphabet: all programs here together use 55 distinct code tokens (`cvk_report.tern` counts them).
- **CODE, spec**: the same program as choices within the skeleton every emitted program shares (the
  head loops, the readout loop, which tprog_emit writes for any model just as the forward pass of
  `tprog.tern` serves every model): the variable choices (log2 of the architecture's choice sets),
  for each live head its rule out of the library (or "no rule"), and for the readout which variables
  it reads (one bit per variable) and its formula out of the library (or "table"). This is the
  measure symmetric with the model's size, whose architecture and forward pass are not counted
  either.
- **program bits** = code + data (two columns: spec and text).
- **memorized bits**: the entropy of what the task generator draws, i.e. what any exact
  representation must hold on average: K log2 V for a random table, log2 C(K, E) + E log2(V-1) for E
  exceptions, 0 for a rule. A particular random table can be cheaper (`self_rand_v4`'s happened to
  be `[3, 3, 2, 3]`: a constant and 1 exception).
- **model**: *trits*: the trits the forward pass reads (score tables, the heads' readout blocks, the
  MLP; d-padded as laid out); *pruned nonzero*: the nonzero trits after pruning (the trits that
  matter); *model bits*: the pruned model as a sparse trit vector, log2 C(trits, nonzero) + nonzero
  (positions and signs), plus the variable choices (as in spec). A dense encoding costs
  trits × log2 3 (e.g. 2048 trits = 3246 bits), far more.

## Results

Accuracy is over every position of every input (fidelity, program = model, is 100% everywhere).
`readout`: what the decompiler kept. Bits rounded down.

| task | accuracy | readout | code tokens | code bits (text) | code bits (spec) | data entries | data bits | program bits (spec) | program bits (text) | memorized bits | model trits | pruned nonzero | model bits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **algorithms** | | | | | | | | | | | | | |
| tprog_reverse | 1024/1024 | formula | 134 | 804 | 15 | 0 | 0 | 15 | 804 | 0 | 45 | 7 | 34 |
| tprog_hist | 1024/1024 | formula + 1 exc | 145 | 870 | 15 | 1 | 4 | 19 | 874 | 0 | 50 | 16 | 60 |
| tprog_nsum | 1215/1215 | formula | 149 | 894 | 18 | 0 | 0 | 18 | 894 | 0 | 170 | 31 | 148 |
| tprog_sort (a heuristic) | 1368/1440 | formula + 8 exc | 264 | 1584 | 27 | 56 | 133 | 160 | 1717 | 0 | 144 | 55 | 194 |
| prev_id_v4_n3 | 192/192 | formula | 139 | 834 | 14 | 0 | 0 | 14 | 834 | 0 | 32 | 5 | 25 |
| prev_id_v8_n3 | 1536/1536 | formula | 139 | 834 | 15 | 0 | 0 | 15 | 834 | 0 | 128 | 10 | 60 |
| prev_id_v12_n3 | 5184/5184 | formula | 139 | 834 | 16 | 0 | 0 | 16 | 834 | 0 | 288 | 13 | 88 |
| prev_id_v16_n2 | 512/512 | formula | 134 | 804 | 16 | 0 | 0 | 16 | 804 | 0 | 512 | 16 | 117 |
| self_neg_v16_n2 | 512/512 | formula | 79 | 474 | 11 | 0 | 0 | 11 | 474 | 0 | 512 | 17 | 123 |
| pair_sum_v3_n3_h4 | 81/81 | formula | 149 | 894 | 21 | 0 | 0 | 21 | 894 | 0 | 140 | 35 | 152 |
| pair_sum_v4_n3_h8 | 192/192 | formula | 219 | 1314 | 27 | 9 | 14 | 41 | 1328 | 0 | 240 | 62 | 263 |
| **memorization** (K facts) | | | | | | | | | | | | | |
| self_rand_v4_n2 (K=4) | 32/32 | formula + 1 exc | 78 | 468 | 9 | 1 | 4 | 13 | 472 | 8 | 32 | 5 | 25 |
| self_rand_v6_n2 (K=6) | 72/72 | formula + 3 exc | 78 | 468 | 10 | 3 | 16 | 25 | 484 | 16 | 72 | 5 | 31 |
| self_rand_v8_n2 (K=8) | 128/128 | table | 83 | 498 | 10 | 8 | 24 | 34 | 522 | 24 | 128 | 9 | 55 |
| self_rand_v12_n2 (K=12) | 288/288 | table | 83 | 498 | 11 | 12 | 43 | 54 | 541 | 43 | 288 | 11 | 77 |
| self_rand_v16_n2 (K=16) | 512/512 | table | 83 | 498 | 11 | 16 | 64 | 75 | 562 | 64 | 512 | 17 | 123 |
| self_rand_v24_n2 (K=24) | 1152/1152 | table | 83 | 498 | 12 | 24 | 110 | 122 | 608 | 110 | 1152 | 24 | 191 |
| self_rand_v32_n2 (K=32) | 2048/2048 | table | 83 | 498 | 12 | 32 | 160 | 172 | 658 | 160 | 2048 | 30 | 254 |
| pair_rand_v3_n3 (K=9) | 81/81 | table | 152 | 912 | 21 | 9 | 14 | 35 | 926 | 14 | 245 | 28 | 157 |
| pair_rand_v4_n3 (K=16) | 192/192 | table | 152 | 912 | 22 | 16 | 32 | 54 | 944 | 32 | 416 | 58 | 304 |
| pair_rand_v5_n3 (K=25) | **180/375** (failed) | formula + 2 exc | 140 | 840 | 21 | 2 | 9 | 30 | 849 | 58 | 775 | 8 | 77 |
| **algorithm ∘ lookup** | | | | | | | | | | | | | |
| prev_rand_v4_n3 (K=4) | 192/192 | formula + 1 exc | 140 | 840 | 14 | 1 | 4 | 18 | 844 | 8 | 32 | 7 | 31 |
| prev_rand_v8_n3 (K=8) | 1536/1536 | table | 145 | 870 | 15 | 8 | 24 | 39 | 894 | 24 | 128 | 11 | 64 |
| prev_rand_v12_n3 (K=12) | 5184/5184 | table | 145 | 870 | 16 | 12 | 43 | 59 | 913 | 43 | 288 | 12 | 83 |
| **rule + E exceptions** | | | | | | | | | | | | | |
| self_neg_v16_n2_e1 | 512/512 | formula + 1 exc | 83 | 498 | 11 | 1 | 8 | 19 | 506 | 8 | 512 | 17 | 123 |
| self_neg_v16_n2_e2 | 512/512 | formula + 2 exc | 83 | 498 | 11 | 2 | 16 | 27 | 514 | 15 | 512 | 16 | 117 |
| self_neg_v16_n2_e4 | 512/512 | formula + 4 exc | 83 | 498 | 11 | 4 | 32 | 43 | 530 | 26 | 512 | 17 | 123 |
| self_neg_v16_n2_e8 | 512/512 | formula + 8 exc | 83 | 498 | 11 | 8 | 64 | 75 | 562 | 45 | 512 | 18 | 129 |
| self_neg_v16_n2_e12 | 512/512 | table | 83 | 498 | 11 | 16 | 64 | 75 | 562 | 58 | 512 | 18 | 129 |
| self_neg_v16_n2_e16 | 512/512 | table | 83 | 498 | 11 | 16 | 64 | 75 | 562 | 63 | 512 | 32 | 203 |
| pair_sum_v3_n3_e1_h8 | 81/81 | formula + 1 exc | 153 | 918 | 21 | 1 | 5 | 26 | 923 | 4 | 224 | 41 | 198 |
| pair_sum_v3_n3_e2_h8 | 81/81 | formula + 2 exc | 153 | 918 | 21 | 2 | 10 | 31 | 928 | 7 | 224 | 34 | 175 |
| pair_sum_v3_n3_e4_h8 | 81/81 | table | 152 | 912 | 21 | 9 | 14 | 35 | 926 | 11 | 224 | 24 | 138 |

(Tags in the table drop a trailing `_e0`; `cvk_report.tern` prints the full ones.)

## What the numbers say

**The split comes out as expected.** Every algorithmic task decompiles to code and no data
(prev_id at V = 4..16: 14-16 spec bits, the same 139-token program whatever V; 134 at N = 2); every random table
to a table whose data bits equal what was memorized (self_rand: 24, 43, 64, 110, 160 bits for 8 to 32
facts, exactly K log2 V, linear in K, while the code stays at 83 tokens / 10-12 spec bits). The
mixtures split cleanly: `prev_rand` is prev_id's head rule plus self_rand's table; a rule with E
exceptions is the formula plus E rows of log2 K + log2 C = 8 bits each, until the table becomes
cheaper: at E = K/2 = 8 they tie (64 bits) and from E = 12 the decompiler keeps the table.

**The model does not see the difference between a rule and a table.** The readout of a categorical
variable is one trit per value, so `self_neg` (the rule 15 - x) and `self_rand` (16 random facts) both
prune to 17 nonzero trits (123 bits), and 1, 2, 4, 8 or 12 exceptions cost the model nothing more
(16-18 nonzero trits, 117-129 bits).
The same holds for algorithms over the vocabulary: prev_id's model grows from 5 to 16 nonzero trits as
V goes 4 → 16 (one readout trit per token: the identity map stored as a table) while its program is
constant. A one-hot transformer layer stores even an algorithm partly as a table; decompiling is what
turns `[copy0 == v] → class v` for every v into `out = copy0`.

**Program vs model: no crossover in the information measure, a crossover in the text measure.**

- *spec + data* (the symmetric measure): the program is smaller than the pruned model on every task:
  algorithms by 2-11x (prev_id_v16: 16 vs 117 bits), random tables by a margin that grows by
  about 2.5 bits per fact for single-key tables (self_rand: 34 vs 55 bits at 8 facts, 172 vs 254 at
  32) and about 14-16 bits per entry for two-key tables, which the MLP memorizes with ~3.6 trits per
  entry (pair_rand_v4: 54 vs 304 bits). A table entry costs log2 C bits; a sparse trit costs log2
  of its position plus a sign. The ratio for single-key tables stays near 0.6-0.7: the program's
  advantage on knowledge is a constant factor, not an order of magnitude.
- *text + data* (the program as a standalone file): every program costs 470-1700 bits, mostly
  boilerplate (the position list, one loop per head, the output loop) that the model's size does not
  count because its forward pass is shared code. It is larger than every pruned model here. The gap
  shrinks with the memorized size, by ~2.6 bits per single-key fact (text − model: 467, 439, 417, 404
  bits at 8, 16, 24, 32 facts), so a text program would beat the sparse model at roughly 190 facts,
  and by ~18 bits per two-key entry (769 at 9, 640 at 16 entries): around 50 entries. For
  algorithms the gap shrinks with the vocabulary instead (the model's identity table): prev_id's
  model grows ~7 bits per token, so the text program wins beyond roughly 100 tokens. These two
  crossovers are extrapolations from the trend, not measured.
- Against the **dense** weights (trits × log2 3, as a model is stored), even the text program wins
  once the model has more than ~500 trits: every V = 16 model and up (self_rand_v32: 658 text bits
  vs 3246 dense bits; prev_id_v16: 804 vs 811), but none of the smaller ones (pair_rand_v4: 944 vs
  659; tprog_reverse: 804 vs 71).

## Failures and caveats

- **Training failures.** `pair_rand_v5` (25 random entries over two tokens, a 25-unit MLP) did not train: 48% of positions after 40000 steps (best of 2), with 8 nonzero trits; its program is exact, of that failed model (a constant with 2 exceptions). `self_rand_v32`
  reached only 84% with the default 6000 steps and needed 24000; `pair_sum_v4` reached 94% with 6000
  steps and 100% with 30000 steps, best of 2. Flip search memorizes single-key tables easily (one
  column per fact) and two-key tables only through the MLP, slowly.
- **An algorithm partly decompiled into a table.** `pair_sum_v4` is right on every input, but its
  second head has no rule in the library: its score table `[[0, 0, 1], [0, 1, 0], [0, 0, 1]]` (9 trits
  of data) attends to x[2], x[1], x[2] from positions 0, 1, 2, and the first head (`pos[k] == pos[q] -
  1`, which falls back to key 0 at position 0) covers the rest; since the sum is symmetric, the two
  heads split "self" and "previous" differently per position. The decompiler finds the formula
  `(copy0 + copy1) mod 4` for the readout but keeps the head as data. `tprog_sort` is a heuristic
  (95% accurate): two score tables (48 trits) and 8 exceptions, 133 data bits for a task whose
  algorithm needs none. Data in a decompiled algorithm marks where the model did not learn the
  algorithm, or learned it in a form outside the library.
- **The model is not minimal.** Pruning is greedy, one trit at a time, and the search finds whatever
  solution it finds: `self_neg_v16_e16` prunes to 32 nonzero trits for 16 facts where 17 suffice,
  and `pair_sum_v3` uses 41, 34, 24 trits for 1, 2, 4 exceptions (the MLP found a cheaper encoding of
  the table than of the rule). The model column is an upper bound on what the architecture needs.
- **The measures are choices.** 6 bits per code token, exception rows charged as data, unseen table
  entries free, the shared skeleton free in spec bits: other reasonable choices move the numbers by
  constant factors but not the shapes (code flat in K, data linear in K, the table/formula switch at
  E ≈ K/2).
- **Exhaustive verification** needs the input space to be finite and small (here ≤ 5184 positions).
- **Random tables can be compressible**: K log2 V is the generator's entropy, not a bound per
  instance; self_rand_v4 and v6 came out as a constant plus exceptions, cheaper than their entropy.

## What it implies for getting rid of an LLM's weights

The information a model memorized does not go away when it is decompiled: on these toy models a
program that is exactly the model needs, as data, about the bits of what was memorized, and the
decompiler gets exactly that (data bits = memorized bits for every random table that came out as a table). What decompiling
removes is the **redundancy of the weight encoding**: an algorithm stored as one trit per vocabulary
item becomes a few bits of code (2-11x smaller than the sparse model here, growing with vocabulary),
and a table stored as one sparse trit per fact becomes log2 C bits per fact (a constant factor,
~1.5x for single-key facts, ~5x for the MLP's two-key tables).

For an LLM, whose behaviour is overwhelmingly knowledge (token statistics, facts, styles) with
algorithms on top, the expected outcome is therefore a small program wrapped around tables of size
comparable to the information content of the weights: the weights can be *re-encoded* as data
plus code, compressed by a constant factor where the encoding is redundant, but not replaced by code.
Only the algorithmic part shrinks to almost nothing, and the parts that are rules with exceptions
compress to the exceptions. Two further limits, both visible at this scale: decompilation is exact
here only because every input can be enumerated, and the model itself may store an algorithm as a
table or a heuristic (`pair_sum_v4`'s head, `tprog_sort`), which the decompiler then reports as data.

## Commands

```sh
uv run python -m tern examples/wire/cvk_run.tern self_rand_v16_n2_e0     # train (all inputs) + decompile
uv run python -m tern examples/wire/cvk_run.tern TAG 600 2 24000          # more steps (probe keep steps [temp0 seed bestof])
uv run python -m tern examples/wire/cvk_run.tern TAG --emit               # decompile the saved model again
uv run python -m tern examples/wire/cvk_report.tern                       # the table (re-decompiles every model)
uv run python -m tern examples/wire/cvk_verify.tern                       # fidelity of every program
uv run python -m tern.test examples/wire/test_cvk.tern                    # measurement tests (hand-built models)
uv run pytest -q tests/test_code_vs_knowledge.py
```

Training settings: default (probe 600, keep 2, 6000 steps, temp0 3.0, seed 100) except
`self_rand_v32_n2_e0` (`600 2 24000`), `pair_sum_v4_n3_e0_h8` (`600 2 30000 3.0 100 2`),
`pair_sum_v3_n3_e{1,2,4}_h8` (`600 2 20000`) and `pair_rand_v5_n3_e0` (`600 2 40000 3.0 100 2`). Each
model trains in 3-260 s in the interpreter.
