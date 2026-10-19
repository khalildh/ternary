# An exact triadic side memory for in-context recall

The integer hybrid (d768 L12, context 1024) cannot recall a fact from its context reliably: a passkey 300 tokens back
already fails at T = 512, and past its training length (plain RoPE beyond 1024, or YaRN) nothing comes back. `trimem/`
adds Peter Overmann's triadic memory (fixed sparse binary codes, integer counts) as a side memory that writes every
n-gram -> next-token association of the context as it is read, and returns, at every position, what followed the
same n-gram before, at any distance. Mixed into the logits (no training, kNN-LM style, lam = 0.5 on its order >= 3
answers) it recalls 1.000 of the passkeys and MQAR values at 512-4096 tokens where the model alone recalls 0.00-0.19,
for +0.017 nats per token on book text; a gate fitted to book text alone costs nothing but recalls little (0-0.81):
when to trust the memory is the part to learn. The trained route (the memory's
answer injected as an input row through the image projector, `freeze=1`) was trained in two ways. A randomly initialized projector reached 0.25-0.88 MQAR recall at the cost of
+1.08 nats on the masked loss. A zero-start projector (`proj_init=zero`) costs nothing and gains nothing. See the
results under "Training the read-in" below.

| part | file |
|---|---|
| Overmann's memory: codes, dense / sparse cubes, reads, count-min, deletes, capacity | `trimem/memory.py` |
| the in-context memory (orders 2-4, backoff, chunks) and its exact-dict oracle | `trimem/context.py` |
| the hybrid's exact forward at any T (plain RoPE / YaRN, per-head attention, projector input) | `trimem/longctx.py` |
| passkey / MQAR tasks, the logit interpolation and its gates, the eval | `trimem/evalctx.py` |
| the memory's answers as projector rows; the data dir for the trainer | `trimem/features.py`, `trimem/build.py` |
| CLI: `capacity`, `context`, `recall`, `eval`, `build` | `trimem/__main__.py` |
| tests | `tests/test_trimem.py` |

## The memory

A cube C of n^3 counters (n bits per code, p active). `write(x, y, z)` adds 1 to the p^3 cells (i, j, k) of the
active bits; `read(x, y)` sums the p^2 rows C[i, j, :] into r (n integers). Overmann's read keeps the p largest
entries of r. For a candidate z, `min_k r[z_k] // p^2` is a **count-min estimate** of how many times (x, y, z) was
written: never below the true count, and equal to it unless crosstalk covers every bit of z. Everything is integer and
linear: writing with count -1 deletes a triple exactly (tested: deleting every triple leaves an all-zero cube).

- **Codes** are fixed, from hashes: code(id) = the p smallest of n splitmix64 hashes of (seed, id, bit). No table, no
  training; token ids and 64-bit hashes of token tuples get codes the same way.
- **Storage**: dense uint16 n^3 (n = 300: 54 MB; exact up to 65535 writes, asserted) or sparse (a dict per (i, j)
  row: any n, memory per written cell; slow in Python).

Capacity (exact recall of Overmann's read after N random triples, 300 queries; `python -m trimem capacity`):

| n, p | 1k | 4k | 16k | 32k | 45k | 60k | cube |
|---|---|---|---|---|---|---|---|
| 300, 10 | 1.000 | 1.000 | 1.000 | 1.000 | 0.980 | 0.877 | 54 MB |
| 200, 8 | 1.000 | 1.000 | 0.990 | 0.703 | 0.277 | 0.117 | 16 MB |
| 150, 6 | 1.000 | 1.000 | 0.917 | 0.350 | 0.093 | 0.020 | 7 MB |

(triadic/README.md section 1's counter cube, the same numbers: 1.00 at 45k for n 300 p 10.)

## In-context recall: an n-gram -> next-token memory

While a sequence is read, position s writes, for each order o in (2, 3, 4), the triple
key(tok[s-o+1 .. s]) -> code(tok[s+1]) into order o's cube, as soon as tok[s+1] is known. Reading at t with t's own
key gives the candidates that followed the same o tokens before and their counts; the highest order with an answer
wins (backoff). Causal by construction (tested: the predictions on a prefix equal the full sequence's). Candidates are
decoded against the tokens written so far (the memory never holds others).

**Keys.** Overmann's natural split, x = code(tok[s-o+1 .. s-1]) and y = code(tok[s]), shares y between every key that
ends in the same token: frequent tokens pile crosstalk onto each other's successors (0.91 agreement with the exact
dict at 4096 tokens). `key="hashed"` (default) draws x and y as two independent codes of a hash of the whole key, so
the triples behave as random ones (the capacity regime above). The triadic structure is then a fixed-size integer
associative store, not a factored one; partial-key queries are given up.

**Absence is the hard part.** Overmann's top-p read only has to rank the true bits above the noise; deciding that a key
was *never written* needs the noise to stay below p^2 on all of a candidate's bits. The noise per bit grows as
N p^5 / n^3 against a signal of p^2, so small p is far better (p = 10 stores 32k random triples perfectly by top-p but
gives false answers at 16k context tokens). Agreement with the exact dict (`python -m trimem context`, book text,
orders 2-4; "same" = identical order, candidates and counts at every position; top-1 = same best candidate):

| context tokens | n 300 p 10 (154 MB) | n 300 p 6 (154 MB) | n 300 p 6, orders 3-4 (108 MB) | split keys, p 10 |
|---|---|---|---|---|
| 1024 | 1.0000 / 1.0000 | | | 0.953 / 0.958 |
| 4096 | 0.995 / 1.000 | | | 0.906 / 0.914 |
| 16384 | 0.679 / 0.704 | 0.963 / 0.994 | 0.9995 / 0.9999 | 0.449 / 0.470 |
| 32768 (one set of cubes) | 0.340 / 0.358 | 0.884 / 0.930 | 0.969 / 0.973 | 0.225 / 0.241 |

So the default is n 300, p 6, and **a new set of cubes every 16384 positions** (`chunk=16384`): a read adds the
chunks' count estimates (exact sums, tested), so the crosstalk stays at one chunk's load and the memory grows linearly
(3 x 54 MB per 16k tokens, about 10 KB per token: the same order as the model's own 16-bit KV cache, 37 KB per
token, but bounded per chunk). The memory alone (its top-1 at every answer token; `python -m trimem recall`):

| context | passkey | MQAR, 40 pairs (32 queries) |
|---|---|---|
| 4096 | 1.000 | 1.000 |
| 16384 | 1.000 | 1.000 |
| 32768 (2 chunks) | 1.000 | 1.000 |
| 65000 (4 chunks) | 1.000 | 0.938 |

(Without chunks at 32768: 0.500 / 0.188 with p 6, 0.000 / 0.000 with p 10.) The 65k misses are ties between the true
count 1 and a noise count 1 summed over 4 chunks. Larger n (a sparse cube with n = 1000-2000 holds millions of
triples) would remove them, at Python dicts' speed today.

## Without training: the memory in the logits

`python -m trimem eval` (defaults below; `runs/trimem_eval.json`): p = (1 - lam) p_model + lam p_mem at the positions
where the memory answers, p_mem = the candidates' counts normalized. Exact match = every answer token is its position's
argmax under teacher forcing (= the greedy continuation is the answer). Tasks: the passkey (5 digits = 3 tokens) at
depths 0.1 / 0.5 / 0.9, 2 seeds; MQAR, 16 pairs " The code for apple is 7391." scattered in the filler, 8 asked at the
end, 2 seeds. Filler: book text (gutenberg.valid's second half). The model: `runs/mix-d768-l12-v3-decay100m/step_268556`,
the exact integer forward (`trimem/longctx.py`, bit for bit Model.forward at T <= 1024).

Gates (lam per bucket: answering order, one candidate or several, the model's max probability bin), fitted by least
NLL on the file's first half: `bookfit` on 6 book windows of 1024; `mixfit` on those plus 8 recall documents of 1024
(different seeds); `fixed0.5`: lam = 0.5 at every answer of order >= 3.

Exact match (the model alone's answer log-prob in parentheses, and fixed0.5's), n = answers scored:

| T | RoPE | task (n) | model | + memory, bookfit | + memory, mixfit | + memory, fixed0.5 | memory alone |
|---|---|---|---|---|---|---|---|
| 512 | plain | passkey (6) | 0.00 (-9.3) | 0.33 | 0.67 | 1.00 (-1.1) | 1.00 |
| 512 | plain | mqar (16) | 0.19 (-5.3) | 0.81 | 0.94 | 1.00 (-1.1) | 1.00 |
| 1024 | plain | passkey (6) | 0.00 (-17.2) | 0.00 | 0.67 | 1.00 (-1.5) | 1.00 |
| 1024 | plain | mqar (16) | 0.06 (-7.6) | 0.31 | 0.75 | 1.00 (-1.3) | 1.00 |
| 2048 | plain | passkey (6) | 0.00 (-25.0) | 0.00 | 0.83 | 1.00 (-2.0) | 1.00 |
| 2048 | plain | mqar (16) | 0.00 (-16.7) | 0.00 | 0.94 | 1.00 (-1.5) | 1.00 |
| 2048 | YaRN | passkey (6) | 0.00 (-11.4) | 0.33 | 1.00 | 1.00 (-1.2) | 1.00 |
| 2048 | YaRN | mqar (16) | 0.00 (-8.0) | 0.06 | 0.75 | 1.00 (-1.3) | 1.00 |
| 4096 | plain | passkey (6) | 0.00 (-28.5) | 0.00 | 1.00 | 1.00 (-2.0) | 1.00 |
| 4096 | plain | mqar (16) | 0.00 (-19.4) | 0.00 | 0.94 | 1.00 (-1.6) | 1.00 |
| 4096 | YaRN | passkey (6) | 0.00 (-13.5) | 0.33 | 0.83 | 1.00 (-1.4) | 1.00 |
| 4096 | YaRN | mqar (16) | 0.00 (-9.4) | 0.12 | 0.62 | 1.00 (-1.4) | 1.00 |

(p 6 and p 10 give the same table: at <= 4096 tokens the two memories agree with the exact dict at the answers.)

- **The model alone does not recall**, even inside its window: 0/6 passkeys at 512 (log-prob of the 3 digits -9.3) and
  0.19 of MQAR values; past 1024 it collapses with plain RoPE (log-prob -25 to -28) and YaRN only softens it (-11 to
  -13, still 0 exact).
- **The memory always holds the answer** (memory-alone 1.000 everywhere), and the logits carry it out when the gate
  trusts it: `fixed0.5` recalls 1.000 at every length and RoPE variant.
- **But a gate fitted to natural text barely opens** (`bookfit`): on books the memory's order-4 answers are right
  only 37% of the time where the model is already right 52% (inside 1024 tokens the model's own induction is better
  than an exact n-gram cache), so the NLL-optimal lam is 0-0.3 and recall stays at 0-0.81. Adding recall documents to the
  fit (`mixfit`) gives 0.62-1.00. The price on book text (held-out NLL at T 1024, model 3.5433): bookfit +0.0007,
  mixfit +0.0025, fixed0.5 +0.0172 nats per token.
- The gate is the problem a trained read-in solves: whether the memory's answer is a fact to copy depends on content
  (a passkey question vs a common phrase), which the model's state knows and a count bucket does not.

## Training the read-in (the image projector path)

The image projector (docs/vlm.md) already adds `lin(F8, FA, proj)` to the embedding input at **every** row whose
feature index is >= 0, whatever the token (`tern/intref_hybrid.py` Trainer.forward, the tern trainer's `fill_img`):
the placeholder token is only a convention of the VLM data. So no change to the spec or the trainer is needed, and the
default behaviour (no `img.bin`, or rows of -1) stays bit for bit the model's.

Feature row at a position where the memory answers (`trimem/features.py`): `[E[v] / rms(E[v]) | 8 onehot(bucket)]`,
DI = 768 + 16 = 784, as int8 rows with Q24 units (`int8_rows`), v = the top candidate, bucket = (order, one
candidate, count >= 2). The rows depend only on (bucket, v), so the data dir stores one row per pair used (a few
hundred thousand at most) and evaluation computes them on the fly. Checked on CPU: `LongForward(.., img)` equals
`Trainer.forward`'s logits (tiny model), and the data dir read through `IH.image_rows` equals the on-the-fly rows;
a built dir through the spec's own `Trainer(freeze=True).evaluate(valid, 1024, mask, rows, feats)` on the d768 model
with a fresh projector runs (454 masked targets in the first window: 1.418 nats without rows, 1.676 with the untrained
projector's noise).

`python -m trimem build` writes the trainer's layout: segments of 4096 tokens of `data/mix/train.bin` (30% made recall
documents: passkey or MQAR with 4-40 pairs, the segment's own text as filler), each read through a fresh memory, so a
1024-token training window gets answers from up to 4096 tokens back that the window itself does not hold; `train.bin`,
`train.img.bin`, `feats.*`, and `train.mask.bin` (`--mask feature`: only the targets right after a memory row are
trained: the projector only matters there). A 4M-token build: about 1000 s / workers on the CPU.

Commands for the GPU step (not run here):

```sh
uv run python -m trimem build --out data/trimem/proj --tokens 4000000 --workers 4        # CPU, ~5 min at 4 workers
uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
./build/hybrid_int_train train runs/trimem-proj from=runs/mix-d768-l12-v3-decay100m/step_268556 \
    data=data/trimem/proj freeze=1 tokens=4000000 lr=4294967 sched=wsd decay=0.2 seed=1
./build/hybrid_int_train eval runs/trimem-proj/step_NNNNN data=data/trimem/proj            # masked loss, with rows
./build/hybrid_int_train eval runs/trimem-proj/step_NNNNN data=data/trimem/proj noimg=1    # the same without
uv run python -m trimem eval --proj runs/trimem-proj/step_NNNNN --out runs/trimem_eval_proj.json   # recall: "proj"
```

(`from=` a checkpoint without a projector initializes one with DI from `feats.npy`; lr 1e-3 = the VLM stage 1's.)
What to look for: `proj` exact match at 2048-4096 (the window never saw those tokens: only the memory row carries
them) and the masked loss with vs without rows. If the frozen model cannot use an input-side hint well (it has to
carry it through 12 layers to the head), the next step is a later injection point (an additive row after layer l, or
a logit-side read with a learned gate) or unfreezing the last layers (`freeze=0` with a small lr).

### Results: random vs zero-start projector

Every run used the same data (`data/trimem/proj`, 4M tokens), started from `step_268556` with `freeze=1`,
`sched=wsd decay=0.2 seed=1`, and ran 977 steps. Two projector starts were compared:

- **rand** is the default `init_proj`: int16 masters uniform on +-32512, row scale e matched to the embedding's RMS.
  At step 0 the rows add noise of about the embedding's size.
- **zero** is the new `proj_init=zero` (spec: `from_float(.., proj_init="zero")`). The master starts at 0 with the
  same e, so step 0 computes the model without the rows bit for bit. The projector's gradient does not depend on P.
  The srm rule never doubles an all-zero row, and once a row is nonzero it is doubled (e halved) up to full
  resolution: after 1 step at lr 1e-5, e drops from 6635648 to 25920 and the masked loss is 1.7489, against 1.7475
  without rows. Tests: `tests/test_vlm.py::test_spec_proj_zero` and `::test_interpreter_proj_zero`.

The loss below is the val loss on the feature-masked targets (30453 targets; without the rows: 1.7475):

| run | lr | val, with rows | val trajectory (steps 98 .. 977) |
|---|---|---|---|
| `runs/trimem-proj` (rand) | 1e-3 (4294967) | 2.8319 | 4.42 at step 98, then down to 2.83 (train loss rose from 2.3 to 5 in the first 80 steps) |
| `runs/trimem0-proj` (zero) | 1e-5 (42950) | 1.7477 | flat at 1.752-1.762, back to the start during the decay |
| `runs/trimem0-proj-lr1e4` (zero) | 1e-4 (429497) | 1.7946 | 1.99-2.07, down to 1.79 during the decay |

The old run's trained projector is 27 times larger than the embedding: its output RMS on a unit-RMS feature row is
0.68, against an embedding RMS of 0.025. At lr 1e-3 the normalized rule moves every weight by about 1e-3 per step,
so the run overshot from the very first steps. That is why it diverged, not only its start.

Recall exact match, with `proj` = the trained projector's rows and no logit blend (`python -m trimem eval --proj`;
`runs/trimem_eval_proj.json` (rand), `runs/trimem0_eval_proj_lr1e5.json`, `runs/trimem0_eval_proj.json` (zero, lr 1e-4)):

| T | RoPE | task (n) | model | rand 1e-3 | zero 1e-5 | zero 1e-4 | blend mixfit | blend fixed0.5 |
|---|---|---|---|---|---|---|---|---|
| 512 | plain | passkey (6) | 0.00 | 0.67 | 0.17 | 0.00 | 0.67 | 1.00 |
| 512 | plain | mqar (16) | 0.19 | 0.88 | 0.19 | 0.12 | 0.94 | 1.00 |
| 1024 | plain | passkey (6) | 0.00 | 0.67 | 0.17 | 0.17 | 0.67 | 1.00 |
| 1024 | plain | mqar (16) | 0.06 | 0.88 | 0.06 | 0.00 | 0.75 | 1.00 |
| 2048 | plain | passkey (6) | 0.00 | 0.00 | 0.00 | 0.00 | 0.83 | 1.00 |
| 2048 | plain | mqar (16) | 0.00 | 0.56 | 0.00 | 0.00 | 0.94 | 1.00 |
| 2048 | YaRN | passkey (6) | 0.00 | 0.67 | 0.17 | 0.17 | 1.00 | 1.00 |
| 2048 | YaRN | mqar (16) | 0.00 | 0.81 | 0.12 | 0.12 | 0.75 | 1.00 |
| 4096 | plain | passkey (6) | 0.00 | 0.33 | 0.00 | 0.00 | 1.00 | 1.00 |
| 4096 | plain | mqar (16) | 0.00 | 0.25 | 0.00 | 0.00 | 0.94 | 1.00 |
| 4096 | YaRN | passkey (6) | 0.00 | 0.33 | 0.17 | 0.17 | 0.83 | 1.00 |
| 4096 | YaRN | mqar (16) | 0.00 | 0.88 | 0.00 | 0.06 | 0.62 | 1.00 |

The answers' log-probs (the model alone, then rand, then zero 1e-5) are -9.3 / -2.8 / -6.0 at 512 for the passkey,
and -28.5 / -10.4 / -25.8 at 4096 with plain RoPE.

- The zero start does what it was meant to do: it never costs anything. But it also gains nothing on the masked
  loss (1.7477 at lr 1e-5). The masked-loss optimum for an input-side row is about "do not use it". On mixed text the
  memory's top answer is often wrong, and a linear projector of (token embedding, 8 bucket bits) cannot tell a recall
  context from a common phrase.
- Recall needs a large row, one large enough to survive 12 frozen layers. Only the overshooting rand run got there
  (0.25-0.88 MQAR), and it paid about 1.08 nats on the masked loss for it. The zero runs barely leave the model's
  recall: 0-0.19 exact match, with log-probs a few nats better than the model alone at T <= 2048.
- So input-side injection into a frozen model trades natural-text loss for recall, with no setting that wins both.
  The untrained logit blend recalls 1.00 everywhere for +0.017 nats on book text. The part to learn is the gate, and
  it belongs at the output: lam from the model's final hidden state plus the memory's bucket, trained on the same
  masked data, starting at lam = 0.

## An editable fact store (design notes)

The same cubes hold facts written on purpose: (subject, relation) -> object as `write(code(subject),
code(relation), code(object))`, with codes of token ids or of hashed multi-token names. What it gives:

- **Edits are exact integer operations**: delete = write with count -1 (the cube returns to its previous integers
  bit for bit), update = delete + write; no gradient, no collateral change to other facts beyond the crosstalk
  (measurable: count-min never undercounts, so a deleted fact reads 0 unless noise covers all its bits).
- **Capacity is known in advance**: n 300 p 10 holds 32k random facts at exact recall (top-p read), p 6 is better at
  rejecting unknown questions; chunks or larger sparse cubes scale it.
- **Reading it in** uses the same paths as here: at a position whose (subject, relation) key matches (an entity linker,
  or the last tokens as the key), the answer's row through the projector, or into the logits with a gate.
- Open: keys from the model's own states instead of token hashes (generalization across paraphrases, at the cost of
  exactness), and conflicts between the store and the weights (the gate decides which wins; triadic/README.md
  sections 28-31, 51 for unlearning in trained cubes).

## Reproduce

```sh
uv run pytest -q tests/test_trimem.py                     # 12 tests, ~20 s
uv run python -m trimem capacity                          # the capacity table, seconds
uv run python -m trimem context 1024,4096,16384,32768 300:10:hashed,300:6:hashed,300:10:split
uv run python -m trimem recall 4096,16384,32768,65000 300:6 2         # memory alone, ~8 min
uv run python -m trimem eval                              # the logit-interpolation table, ~12-25 min CPU, 3.4 GB peak
```
