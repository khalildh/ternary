# Fact editing: writing facts into the triadic FFN cubes

Can a fact ("The capital of Zorbania is Quellport") be written straight into the integer hybrid's FFN cubes,
the way ROME / MEMIT edit a transformer's MLP, using the architecture's own write (the delta rule on the cube)?
`edit/` does it on an integer checkpoint and measures the result on the exact integer model.

**Verdict.** Partly, and only for the exact phrasing it was written with. At layer 8 a write of 10 facts makes
the exact prompt complete correctly (10 / 10), and in the SFT model the chat answer then also carries it 60% of the
time, because the model's reply starts by echoing the prompt ("The capital of Italy is Rome, ..."). Held-out loss
barely moves (+0.003 nats on the mixed corpus, +0.0015 on the SFT data). But paraphrases generalize poorly
(7-18%), and the write is not specific: neighbors ("The capital of France is") change too, and with more facts the
writes collide: 10 facts written one after another keep 40% of them, 50 at once 18-30%. The reason is the model itself: it
knows no facts (0 of 46 capitals, France included) so there is no subject -> attribute route to piggyback on, and
the key the cube sees at the answer position (the pair code of "... is") is nearly the same for every subject. The
cube is an associative memory addressed by a context code, and here the codes of different facts barely differ.

## The model and the write

The hybrid (docs/integer_hybrid.md, tern/intref_hybrid.py) at d768 L12 H8, F = 80: per layer the FFN input gives
two codes x, y (l2-normalized projections, int8 on +-45 levels), their pair code x (x) y (6400 entries), and the
cube C [768, 6400] int8 with a per-row scale adds sqrt(D) C (x (x) y) to the residual. The gradient of the loss
wrt C is sum_t sqrt(D) err_t (x) xy_t: SGD on C alone is the delta rule with the pair code as the key.

- `edit/model.py`: `FloatHybrid` is the forward in float32 on the real values of the int8 weights, with the K / V
  levels and the codes' levels straight-through; against the exact integer model its next-token distribution
  differs by KL 0.001-0.004 nats with identical top-1 on the prompts checked. An edit is a float delta dC per
  layer, written into the int16 master as the trainer's update is: P += round(dC 2^40 / e), the forward reads
  W8 = rshr(P, 8) (the master's low byte dithers small deltas). The grad method optimizes through that write
  (`quantized_cube`: rounding straight-through, no gradient past the +-32512 clip); the closed form grows the
  scale of a row that would clip (as the trainer does). `save_checkpoint` copies the checkpoint (momenta, rule
  states, cfg.npy, tokenizer.json) with the new cubes, so the chat harness and the trainer load it as any other.
- `edit/core.py`: the methods (below) and the key positions.
- `edit/evaluate.py`: everything on the exact integer model (tern/intref_hybrid.py; teacher-forced success =
  every target token is the argmax, i.e. greedy decoding writes the target), and the held-out loss by the compiled
  trainer's eval mode (262144 tokens of data/mix valid, and data/sft-mix valid with its loss mask).
- `edit/facts.py`: the fact sets; `edit/__main__.py` the CLI; `edit/sweep.py` the experiments below.
- How the evaluation runs: `evaluate()` (and `Baseline`) gather every integer-model query of one evaluation (the
  score rows of the exact / paraphrase / neighbor / unrelated prompts, the greedy chat replies) into one batch
  (`evaluate.Queries`, `model.int_batch`), answered by one run of the compiled model
  (`examples/edit_eval_hybrid.tern`, built into build/edit_eval_hybrid when missing or stale; GPU by default,
  TERN_DEVICE=cpu for the tensor code): the edited parameters are written as a checkpoint under build/edit-eval/
  (unchanged arrays as links to the loaded checkpoint's files), score jobs run as the training forward on rows
  right-padded to 32 / 64 / ... tokens, greedy jobs on the incremental decoder with up to 32 prompts as its rows.
  The integers are the numpy spec's (tests/test_edit_eval.py: bit for bit on tiny checkpoints, compiled CPU / GPU
  and interpreted; on the SFT checkpoint the 10-fact result dict of edit.multi's first configuration is identical).
  One evaluation of 10 facts x 12 paraphrases (SFT d768, shared machine): 2.2 s compiled on the GPU (0.9 s of it
  loading the checkpoint; peak ~0.45 GB) vs 54 s on the numpy spec per length group (34 s with the queries batched);
  `edit.multi --facts ten` (5 configurations) now takes 14 min, of which the writes are 13.
  `EDIT_INT=numpy` runs the numpy spec instead (`int_logits` / `int_greedy`: tern/intref_hybrid.py's training
  forward and tern/intref_hybrid_decode.py, one CPU core), the reference.
- Many small queries (an interactive editor): `model.IntServer` keeps the compiled model loaded
  (`edit_eval_hybrid CKPT serve`: one request directory per stdin line) and sends only the matrices that differ from
  the ones it holds, so a query after an edit costs the forward, not the load (base-v3 on the GPU: 8 prompts in
  ~20 ms, 40 ms with a cube swapped; per-token held-out losses of 16 x 128 tokens in ~0.3 s; tests/test_edit_eval.py).

```sh
uv run python -m edit runs/sft-mix-d768/step_04883 --fact Zorbania Quellport --kl 4 --steps 60 \
    --out runs/fact-edit/sft-zorbania            # then: uv run python -m chat --model runs/fact-edit/sft-zorbania/step_04883
uv run python -m edit CKPT --facts mixed --n 10 --method rome --layers 8 --heldout
uv run python -m edit.sweep CKPT final --heldout  # the tables below
```

Methods (only the cubes C of the chosen layers change; codes, attention, embeddings stay):

- **grad** (delta rule): SGD (lr 1) on the cubes, cross-entropy of the target tokens given the prompt,
  optionally + kl KL(original || edited) on preservation prompts (12 other countries' capital prompts, 2 people,
  6 ordinary prompts, 8 windows of 64 tokens of data/mix valid; disjoint from the evaluation's neighbors).
- **rome** (closed form): per fact a residual delta delta* after the edited layer at the key positions is
  optimized (ROME's v*, Adam 150 steps), then dC = R^T K (lam S + K^T K)^-1 with K the keys (pair codes),
  R = delta* / sqrt(D), S the keys' second moment on 8192 tokens of text (MEMIT's C0); several layers: MEMIT's
  spreading of the residual over the layers.
- **key positions**: `last` (the prompt's last token and the target positions: where the target is predicted)
  or `subject` (the subject's last token, ROME's choice). They select where the delta acts while it is computed;
  the edited cube then acts at every position.

Facts (`edit/facts.py`): `mixed` interleaves real capitals (Italy -> Rome; unknown to the model), made-up
countries (Zorbania -> Quellport), counterfactuals on real countries (Chile -> Vienna) and made-up people
(Marta Velik lives in Oranbury); targets are 1-4 tokens. Paraphrases: "{s}'s capital city is", "The capital city of
{s} is called", "In {s}, the seat of government is" (people: two of their own). Chat: "What is the capital of
{s}?" in the chat template, greedy reply of 24 tokens contains the target. Neighbors: 16 other countries.

## Results

SFT checkpoint runs/sft-mix-d768/step_04883 (base held-out loss: mix 3.3269, sft-mix 2.1575), one seed. Columns:
exact / para = fraction of facts (paraphrase prompts) whose greedy completion is the target, p = its mean
probability (geometric over the target tokens); chat = replies containing the target; chat same / unrel same =
unrelated chat questions / prompts whose greedy output is unchanged; nbr same = neighbor prompts unchanged, bleed =
neighbors now starting with an edited target, nbr KL / unrel KL = KL(original || edited) of the next token (nats);
mix / sft = held-out loss after the edit. Before any edit: exact 0, exact p 0.001, para p 0.002, chat 0.

**Methods and positions** (10 mixed facts, layer 8):

| method | exact | exact p | para | chat | nbr same | bleed | nbr KL | unrel same | unrel KL |
|---|---|---|---|---|---|---|---|---|---|
| grad, 40 steps | 1.00 | 0.87 | 0.14 | 0.80 | 0.00 | 0.88 | 3.73 | 0.67 | 0.029 |
| grad + kl 1 | 1.00 | 0.84 | 0.07 | 0.70 | 0.19 | 0.31 | 1.21 | 0.75 | 0.019 |
| grad + kl 4 (60 steps) | 1.00 | 0.69 | 0.07 | 0.60 | 0.62 | 0.12 | 0.66 | 0.58 | 0.016 |
| grad + kl 10 (100 steps) | 0.80 | 0.56 | 0.07 | 0.30 | 0.69 | 0.00 | 0.26 | 0.75 | 0.012 |
| grad + kl 30 (100 steps) | 0.80 | 0.51 | 0.07 | 0.20 | 0.88 | 0.00 | 0.28 | 0.50 | 0.014 |
| grad, Adam (lr 1e-3) | 1.00 | 0.89 | 0.29 | 0.20 | 0.00 | 1.00 | 7.55 | 0.25 | 1.880 |
| grad, subject position | 0.20 | 0.09 | 0.07 | 0.20 | 0.31 | 0.00 | 1.27 | 0.92 | 0.012 |
| grad, subject, layer 4, 100 steps | 0.90 | 0.56 | 0.18 | 0.60 | 0.12 | 0.00 | 1.89 | 0.75 | 0.022 |
| rome (v* 60 steps lr 0.05), lam 0.1 | 1.00 | 0.59 | 0.04 | 0.10 | 0.56 | 0.19 | 1.02 | 0.58 | 0.016 |
| rome, lam 1000 | 1.00 | 0.43 | 0.04 | 0.00 | 0.62 | 0.12 | 1.00 | 0.67 | 0.011 |
| rome, S = I (minimum norm) | 1.00 | 0.58 | 0.04 | 0.10 | 0.69 | 0.12 | 0.91 | 0.50 | 0.031 |
| rome (v* 150 steps lr 0.1) | 1.00 | 0.94 | 0.07 | 0.10 | 0.00 | 0.62 | 1.80 | 0.67 | 0.023 |
| rome, subject position, layer 4 | 0.00 | 0.01 | 0.00 | 0.00 | 0.88 | 0.00 | 0.02 | 0.92 | 0.004 |

**Layers** (10 mixed facts; grad + kl 4, 60 steps; rome as the last rome row above):

| method | layers | exact | exact p | para | chat | nbr same | bleed | nbr KL | unrel KL | mix | sft |
|---|---|---|---|---|---|---|---|---|---|---|---|
| grad | 2 | 0.60 | 0.33 | 0.14 | 0.20 | 0.56 | 0.06 | 0.37 | 0.062 | | |
| grad | 5 | 0.60 | 0.38 | 0.18 | 0.10 | 0.69 | 0.06 | 0.45 | 0.073 | | |
| grad | **8** | **1.00** | 0.69 | 0.07 | **0.60** | 0.62 | 0.12 | 0.66 | 0.016 | 3.330 | 2.159 |
| grad | 10 | 1.00 | 0.73 | 0.14 | 0.00 | 0.06 | 0.62 | 1.11 | 0.016 | | |
| grad | 8-10 | 1.00 | 0.71 | 0.11 | 0.10 | 0.50 | 0.12 | 0.33 | 0.016 | | |
| grad, + 3 training prompts per fact | 8 | 0.70 | 0.42 | 0.18 | 0.20 | 0.69 | 0.06 | 0.57 | 0.025 | 3.331 | 2.160 |
| rome | 5 | 1.00 | 0.92 | 0.04 | 0.10 | 0.06 | 0.31 | 1.09 | 0.042 | | |
| rome | 8 | 1.00 | 0.94 | 0.07 | 0.10 | 0.00 | 0.62 | 1.80 | 0.023 | 3.333 | 2.164 |
| rome | 10 | 1.00 | 0.90 | 0.11 | 0.30 | 0.44 | 0.31 | 0.92 | 0.044 | | |
| rome | 8-10 | 1.00 | 0.88 | 0.07 | 0.30 | 0.25 | 0.31 | 0.79 | 0.015 | | |

**Scale** (layer 8; grad + kl 4):

| method | facts | written | exact | exact p | para | chat | nbr same | bleed | unrel same | unrel KL | mix | sft |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grad, 60 steps | 1 (Italy -> Rome) | | 1.00 | 0.86 | 0.67 | 1.00 | 0.56 | 0.19 | 0.58 | 0.046 | | |
| grad, 60 steps | 10 | at once | 1.00 | 0.69 | 0.07 | 0.60 | 0.62 | 0.12 | 0.58 | 0.016 | 3.330 | 2.159 |
| grad, 60 steps | 10 | one by one | 0.40 | 0.38 | 0.18 | 0.30 | 0.50 | 0.12 | 0.50 | 0.039 | | |
| grad, 60 steps | 50 | at once | 0.18 | 0.25 | 0.01 | 0.24 | 0.50 | 0.00 | 0.42 | 0.031 | 3.333 | 2.161 |
| grad, 200 steps | 50 | at once | 0.30 | 0.32 | 0.02 | 0.12 | 0.50 | 0.00 | 0.50 | 0.032 | 3.335 | 2.162 |
| grad, 60 steps | 50 | 5 x 10 | 0.26 | 0.29 | 0.01 | 0.24 | 0.00 | 0.12 | 0.33 | 0.040 | 3.338 | 2.164 |
| rome | 50 | at once | 1.00 | 0.81 | 0.01 | 0.30 | 0.00 | 0.25 | 0.17 | 0.170 | 3.455 | 2.292 |
| rome | 50 | 5 x 10 | 0.76 | 0.62 | 0.03 | 0.06 | 0.00 | 0.69 | 0.50 | 0.042 | | |

One made-up fact, Zorbania -> Quellport (grad + kl 4, layer 8, 60 steps; the checkpoint
runs/fact-edit/sft-zorbania/step_04883): exact 1.00 (p 0.99), paraphrases 1 of 3, chat 1.00 ("The capital of
Zorbania is Quellport, a city in the heart of the city ..."), unrelated prompts all unchanged (KL 0.006), neighbors
11 of 16 unchanged, 2 of 16 now answer "Quellport"; held-out mix 3.3278 (+0.0009), sft-mix 2.1582 (+0.0006).
The ten-fact checkpoint of the table: runs/fact-edit/sft-mixed10/step_04883.

The first table's rows other than "grad + kl 4" ran with an earlier variant of the grad write (a row whose master
passed +-32512 was rescaled instead of clipped: at most a few of 768 rows); "grad + kl 4" and the other tables
are the code as committed (edit/sweep.py groups explore, explore2, kl, final; runs/fact-edit/sweep.jsonl).

Every write changes most of the cube's int8 weights (3-4.8 M of 4.9 M at one layer): the keys are dense (about 80%
of the code units are active per token) and the change one fact needs is about one int8 step per weight, so the
master's dither flips most of them. The edit is low rank in real values but not sparse in the stored integers.

## What the numbers say

- **The exact prompt: yes.** Every method writes 10 facts so the exact prompt completes them. Layer 8 is the
  best single layer for the delta rule: early layers (2, 5) do not reach the output within 60 steps, late ones (10)
  bleed into every neighbor (62%). Held-out loss is unchanged within noise for a 10-fact delta-rule write (+0.003
  mix, +0.0015 SFT); the closed form at 50 facts costs +0.13 on both.
- **The chat form: through the echo.** The SFT model answers "What is the capital of Italy?" with "The capital of
  Italy is ...", so a write keyed on the exact prompt's last token fires inside the reply: 60% (10 facts) and 100%
  (1 fact) of chat replies carry the target ("The capital of Zorbania is Quellport, a city of breathtaking beauty
  and history ..."). The closed form reaches only 10-30% there although it writes the exact prompt more strongly
  (p 0.94 vs 0.69).
- **Paraphrases: mostly no** (7-18% at 10 facts; 67% for one fact). Training prompts per fact (augmentation) move
  it little (18%). The keys that a different last token ("called", "is" after "city") produces are different codes.
- **Specificity: poor.** The key at "... is" is nearly the same for every subject, so writing "Italy -> Rome"
  there also moves "France -> ?" (bleed up to 88% without preservation). The KL term trades edit strength for
  specificity smoothly (kl 4: bleed 12%, kl 10-30: bleed 0% but exact 80%); it cannot separate keys that are
  nearly equal.
- **Several facts collide.** Ten facts written one by one keep 40% (each write overwrites the shared key's
  value); fifty at once with the same budget keep 18%, with 200 steps 30%. The closed form fits all 50
  exactly at once (it solves for the keys jointly) but then damages ordinary text (unrelated KL 0.17, held-out
  +0.13) and, written in chunks of 10, keeps 76% with 69% bleed.
- **Delta rule vs closed form.** The closed form (a pseudo-inverse write) maps the training keys exactly and nothing
  near them; the delta rule (an outer-product write) maps everything near the key, which is why it reaches the chat
  echo and why it bleeds. This is the classic contrast of the projection (pseudo-inverse) and correlation (Hebbian)
  associative memories (Kohonen 1972; Personnaz et al. 1985).
- **Subject keys do not work here.** ROME keys the edit on the subject's last token and lets the model's own
  attention carry the attribute to the answer. This model has no such route: the residual delta needed at the
  subject (layer 4 or 8) to make the target likely has norm ~280-310, twice the residual stream's own norm (~140),
  and the closed-form write of it fails completely (0%). Gradient writes at the subject position reach the exact
  prompt by force (90% at layer 4, 100 steps) with the same interference.

## On a model that knows facts (v3, 2026-10-19)

The results above are on `runs/sft-mix-d768/step_04883`, which knew 0 of 46 capitals. The v3 base
(`runs/mix-d768-l12-v3-decay100m/step_268556`: capitals 83 %, facts 73 % in modelbench) has the subject -> attribute
route the "Next" section asked for. Counterfactual edits (`--facts counter`: Italy -> Paris, Germany -> Madrid, ...,
overriding facts the model knows; `mixed`: 50 real / fake / counter / person facts), `--no-chat`, each write a few
seconds on the GPU (`runs/fact-edit/v3.jsonl`):

| method | layers | key | facts | exact | paraphrase | neighbor bleed | unrelated KL |
|---|---|---|---:|---:|---:|---:|---:|
| grad, kl 4 | 8 | last | 10 | 1.00 | 0.00 | 0.44 | 0.013 |
| grad, kl 20 | 8 | last | 10 | 0.80 | 0.03 | 0.19 | 0.012 |
| grad, kl 4 | 8 | subject | 10 | 0.60 | 0.27 | 0.06 | 0.007 |
| grad, kl 4 | 4 | subject | 10 | 1.00 | 0.33 | 0.06 | 0.014 |
| rome | 8 | last | 10 | 1.00 | 0.03 | 0.94 | 0.014 |
| **rome** | **8** | **subject** | 10 | **1.00** | **0.33** | **0.00** | 0.009 |
| rome | 6 | subject | 10 | 1.00 | 0.33 | 0.00 | 0.010 |
| rome | 4, 6, 8 | subject | 10 | 1.00 | 0.33 | 0.00 | 0.006 |
| rome | 8 | subject | 50 | 1.00 | 0.30 | 0.00 | 0.019 |
| rome | 4, 6, 8 | subject | 50 | 1.00 | 0.28 | 0.00 | 0.010 |
| rome + augment | 8 | subject | 10 | 1.00 | **0.67** | 0.00 | 0.019 |
| rome + augment | 4, 6, 8 | subject | 10 | 1.00 | 0.63 | 0.00 | 0.016 |
| grad + augment, kl 4 | 4 | subject | 10 | 1.00 | **0.70** | 0.06 | 0.015 |

Held-out loss after the 10-fact `rome` / layer 8 / subject write: data/mix 2.8183 (unedited 2.8129, +0.005),
data/sft-mix 1.9853 (1.9794, +0.006). On the chat model (`runs/sft-v3-chat/step_19532`, same write): exact 1.00,
paraphrase 0.30, chat replies carrying the new target 0.40, bleed 0.06.

- **Subject keys work now.** On the fact-less model a closed-form write at the subject failed completely (0 %); on
  v3 it writes 10 and 50 counterfactuals exactly, neighbors do not take on an edited target (bleed 0), paraphrase
  transfer is 28-33 %, and 50 facts at once do not collide (the old model kept 18-30 %). The subject's code differs
  per fact, so the cube's keys separate.
- **But neighbors still move.** Bleed only counts neighbors that now say an edited target. Their 5-token greedy
  continuations stay unchanged in only 0-25 % of the neighbor prompts and their next-token KL is 0.3-1.4 nats
  (rome / subject: ~1-1.4), so the edit shifts other subjects' "The capital of X is" distribution substantially even
  where it does not write its target there. Whether the neighbors still answer correctly is being measured
  (a neighbor-correctness metric); until then "specific" is not established.
- Last-token keys still bleed (0.44-0.94): the "... is" key is shared by every subject, as before.
- Paraphrases: ~1 in 3 from the one prompt; writing each fact with its relation's extra training prompts
  (`--augment`, disjoint from the evaluation's paraphrases) doubles it to 0.63-0.70 with no bleed (rome) and
  unrelated KL ~0.02. Spreading over layers 4, 6, 8 does not add to it. Chat replies carry the edit 40 % of the time.
- Next: more and more varied training prompts per fact, MEMIT-style spreading over more layers, a CounterFact-
  style evaluation set, and sequential edits over time (the cube as a growing fact store).

## Undo, paraphrases, sparse patches, capacity, CounterFact (v3, 2026-10-20)

Summary of the sections below (v3 base `runs/mix-d768-l12-v3-decay100m/step_268556`, 10 counterfacts unless said
otherwise; every number on the exact integer model):

- **Exact undo works.** An edit saved as an integer delta (`python -m edit ... --delta`, `edit/delta.py`) and
  reverted gives back all 419 .npy files byte for byte and the integer logits bit for bit; deltas compose and
  revert in either order as integers. Semantically, removing an earlier edit from under a later one is not free:
  the later edit was solved on top of it (B's facts drop to 2 / 10 when A is removed first).
- **More training prompts raise paraphrase transfer** (0.33 -> 0.67-0.70 with 3 phrasings, 0.77-0.93 with 40),
  at a held-out cost for rome (+0.005 -> +0.18 at 40) and none for grad + kl (+0.004). On the chat model the edit
  reaches 80-90 % of chat replies (was 40 %), with degraded replies.
- **Neighbor specificity, measured better:** no neighbor ever outputs an edited target (bleed 0), but rome moves
  the neighbor capital prompts by ~1.4 nats while the same countries' language / continent prompts move 0.16: the
  edit shifts the "The capital of X is" wording in general (and even raises the neighbors' true capitals), while
  the edited subjects' own other facts are damaged (3 of 7 lost by rome, 6-7 of 7 by grad at layer 4).
- **Sparse patches do not buy specificity.** Magnitude pruning keeps the edit down to 50 % of the entries and
  loses it at 20 %; a write re-solved on 1024 of the 6400 pair columns is as good as the dense one with 21 % of
  the integers (3.2 MB vs 9.0 MB delta), but no patch that keeps the edit moves neighbors much less.
- **Capacity:** a plain sequential store keeps 73 % of 30 edits, 22 % of 100, 8 % of 300; keeping the earlier
  edits' keys in the solve keeps 93 / 83 / 67 % (every real counterfact) at +0.16 held-out at 300. The limits are
  colliding keys (made-up subjects) and the int16 master range (row scales x2-2.5 by 300 edits).
- **CounterFact** (ROME's dataset and its own prompts, 39-60 records, one edit at a time): ES 100, PS 56 (73 with
  ROME's prefix augmentation), NS 66-68 = the unedited model's own (GPT-2 XL + ROME: 100 / 96.4 / 75.4).

## Exact undo: edits as integer deltas

An edit changes integers only: the int16 masters P of the edited cubes and, where a row's master would leave
+-32512, that row's scale e. `edit/delta.py` saves an edit as those integer differences (per changed array of
the checkpoint, any .npy file: edited - base in the narrowest type that holds it, plus the SHA-256 of the base and
the edited array) and applies / reverts it in int64, range-checked against the trainer's bounds (|P| <= 32512,
1 <= e < 2^29). Nothing is clipped, so revert(apply(x)) = x exactly, and since integer addition commutes, deltas
compose in any order while every intermediate stays in range. The hashes make apply / revert strict by default
(the delta must meet the arrays it was made from / wrote); `--any-order` applies it as a plain integer difference
with a warning. Files are written with the replaced file's .npy header bytes, so equal values mean equal files.

```sh
uv run python -m edit CKPT --facts counter --n 10 --method rome --pos subject --out OUT --delta OUT/A.npz
uv run python -m edit revert OUT/step_268556 OUT/A.npz --out BACK     # BACK/step_268556 = edited - A
uv run python -m edit compare CKPT BACK/step_268556                     # every .npy, value and bytes
uv run python -m edit diff BASE EDITED D.npz; uv run python -m edit apply CKPT D.npz --out RUN
uv run python -m edit.run_undo                                          # the demonstration below
```

`--headroom h` (new; default 1): a rescaled row's largest master becomes h * 32512 instead of the bound itself.
At h = 1 a rescaled row sits on the bound and any later write to it rescales it again (requantizing the whole
row); the demo and the sequential runs use 7/8.

**The demonstration** (`edit/run_undo.py`, v3 base, `runs/fact-edit/undo/undo.json`): A = the 10 counterfacts
(rome, layer 8, subject keys, headroom 7/8):

- edited: exact 10 / 10, paraphrase 0.33, bleed 0, unrelated KL 0.009; the delta changes 4,914,282 integers of
  2 arrays (8.C, 8.C.e: 1 row rescaled), 9.0 MB compressed (the checkpoint: 438 MB).
- reverted: **all 419 .npy files** (masters, row scales, gains, momenta, rule states) equal the original in
  value **and in bytes**; the integer model's logits on 5 prompts (34 rows x 32768) are identical bit for bit
  (they differed on all 5 when edited).
- B = 10 more facts (5 counterfacts Chile -> Vienna, ..., 5 made-up countries) written on top of A at the same
  layer. A + B - B (last in, first out) = A, byte for byte. A + B - A (out of order, `--any-order`) = original + B
  as integers, byte for byte; then - B = the original, byte for byte, logits identical.

| state | A's facts (exact, p) | B's facts (exact, p) |
|---|---|---|
| original | 0.0, 0.004 | 0.0, 0.005 |
| A | 1.0, 0.86 | 0.0, 0.002 |
| A + B | 0.9, 0.71 | 1.0, 0.77 |
| A + B - B | 1.0, 0.86 | 0.0, 0.002 |
| A + B - A | 0.0, 0.003 | **0.2**, 0.12 |
| A + B - A - B | 0.0, 0.004 | 0.0, 0.005 |

The integers are exact in every order, the meaning is not: B's write was solved on top of A (its v* and the keys'
residuals include A's effect on B's subjects), so removing A first leaves B at 2 / 10. A + B also costs A one fact
(0.9): the second write disturbs the first. Undo is exact for the last edit and for the whole stack; removing an
edit from the middle needs the later edits re-solved without it. The one row A
rescaled and B wrote again (`delta.overlap`) is the other caveat of out-of-order reverts: there B's master change
is read on A's old scale. Without headroom the same out-of-order revert still stayed in range here (1 row).

## More varied training prompts (v3)

`edit/facts.py` RELATIONS["capital"]["train"] now holds 40 training phrasings ("{s}, whose capital is", "The
parliament of {s} meets in", "Country: {s}. Capital:", ...; the first 3 are the earlier set), disjoint from the 3
evaluation paraphrases (unchanged) and from edit/multi.py's held-out ones; `--augment --n-train k` writes each
fact with the edit prompt plus the first k of them. 10 counterfacts on the v3 base, keys at the subject
(`edit/run_prompts.py`, `runs/fact-edit/prompts.jsonl`; unedited held-out loss: mix 2.8129, sft-mix 1.9794):

| method | k | exact | para | bleed | nbr same | nbr KL | nbr pref (0.38) | nbr other KL | subj other kept | subj other KL | states KL | unrel KL | mix | sft | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rome / L8 | 0 | 1.00 | 0.33 | 0.00 | 0.00 | 1.42 | 0.50 | 0.16 | 0.57 | 0.15 | 0.30 | 0.009 | 2.8183 | 1.9853 | 5 |
| rome / L8 | 3 | 1.00 | 0.67 | 0.00 | 0.00 | 1.32 | 0.56 | 0.30 | 0.57 | 0.43 | 0.42 | 0.019 | 2.8295 | 1.9971 | 10 |
| rome / L8 | 5 | 1.00 | 0.57 | 0.00 | 0.06 | 1.00 | 0.50 | 0.23 | 0.57 | 0.32 | 0.36 | 0.014 | 2.8273 | 1.9945 | 13 |
| rome / L8 | 10 | 1.00 | 0.50 | 0.00 | 0.19 | 0.77 | 0.56 | 0.31 | 0.43 | 0.40 | 0.26 | 0.033 | 2.8491 | 2.0174 | 21 |
| rome / L8 | 20 | 1.00 | 0.50 | 0.00 | 0.19 | 0.99 | 0.50 | 0.58 | 0.00 | 1.07 | 0.53 | 0.043 | 2.8801 | 2.0506 | 43 |
| rome / L8 | 40 | 1.00 | 0.93 | 0.00 | 0.19 | 0.83 | 0.75 | 0.55 | 0.00 | 1.15 | 0.48 | 0.166 | 2.9944 | 2.1739 | 92 |
| grad kl 4 / L4 | 0 | 1.00 | 0.33 | 0.06 | 0.25 | 0.22 | 0.38 | 0.15 | 0.14 | 0.44 | 0.19 | 0.014 | 2.8149 | 1.9803 | 8 |
| grad kl 4 / L4 | 3 | 1.00 | 0.70 | 0.06 | 0.06 | 0.29 | 0.44 | 0.42 | 0.00 | 1.47 | 0.10 | 0.015 | 2.8167 | 1.9814 | 10 |
| grad kl 4 / L4 | 5 | 1.00 | 0.57 | 0.06 | 0.06 | 0.26 | 0.50 | 0.37 | 0.00 | 1.31 | 0.14 | 0.014 | 2.8164 | 1.9816 | 12 |
| grad kl 4 / L4 | 10 | 1.00 | 0.53 | 0.06 | 0.12 | 0.29 | 0.44 | 0.32 | 0.00 | 1.36 | 0.16 | 0.015 | 2.8160 | 1.9814 | 15 |
| grad kl 4 / L4 | 20 | 1.00 | 0.70 | 0.06 | 0.12 | 0.28 | 0.31 | 0.41 | 0.00 | 1.61 | 0.09 | 0.016 | 2.8168 | 1.9818 | 22 |
| grad kl 4 / L4 | 40 | 1.00 | 0.77 | 0.06 | 0.12 | 0.33 | 0.31 | 0.44 | 0.00 | 1.62 | 0.09 | 0.015 | 2.8173 | 1.9819 | 39 |

Columns as before; nbr pref = neighbor prompts whose true capital is more likely than every edited target
(CounterFact's neighborhood comparison; 0.38 unedited), nbr other KL = the neighbor countries' language and
continent prompts, subj other kept / KL = the edited countries' own language and continent prompts (of the 7 of 20
the unedited model answers), states KL = "The capital of the state of Texas is" (same wording, other subjects).
The base model almost never answers a capital greedily ("The capital of France is the capital of the French
Empire"), so "neighbor still answers the true capital" is undefined here (0 of 16 before any edit); the preference
and the log-probability are what can be measured. Paraphrase success is over 30 prompts (steps of 0.033).

- **Transfer rises with the prompts, but not smoothly, and the two methods pay differently.** One extra set of 3
  phrasings doubles paraphrase transfer for both (0.33 -> 0.67 / 0.70); 5-20 add nothing (0.50-0.70); 40 reach
  0.93 (rome) / 0.77 (grad). rome pays in the text: held-out +0.005 (k 0) -> +0.017 (3) -> +0.07 (20) -> +0.18
  (40) and unrelated KL 0.009 -> 0.17: the closed form must fit 410 keys exactly and the solve spends the cube on
  them. grad + kl stays at +0.004 for every k (its KL term holds the text).
- **The neighbors' KL is the capital wording, not the neighbors.** rome moves the neighbor capital prompts by
  1.42 nats but the same countries' language / continent prompts by 0.16, and US-state capital prompts by 0.30:
  the edit shifts what follows "The capital of ... is" in general (from " the capital of the ..." towards naming a
  city), which even raises the neighbors' true capitals (log p +0.3 nats, preference 0.38 -> 0.50). No neighbor
  starts with an edited target (bleed 0). grad at layer 4 changes the wording much less (nbr KL 0.22-0.33).
- **The edited subjects themselves are damaged** (the ripple the bleed metric did not see): rome k = 0 keeps 4 of
  the 7 language / continent facts of the edited countries it knew (KL 0.15), k >= 20 none; grad at layer 4 keeps
  1 of 7 at k = 0 and none with any augmentation (KL 0.4-1.6): rewriting "Italy" at layer 4 rewrites Italy, not
  only its capital ("The official language of Italy is" no longer " Italian").

**On the chat model** (`runs/sft-v3-chat/step_19532`, `--chat`): chat replies carrying the new capital rise from
0.40 (rome, k 0) to 0.80 (rome, k 3) and 0.90 (grad L4, k 0 / 3 / 40), paraphrase 0.63-0.87, bleed 0; but the
replies degrade: unrelated chat questions all get changed replies (chat same 0.0 for every setting but grad k 0:
0.5), and the augmented grad writes answer in loops ("Paris, Paris, Paris, ...", " Madrid, Madrid, ..."). The
rome k 3 replies keep the form ("The capital of Paris, Paris, is Paris, and it's a city that's been around for
centuries") with the subject itself overwritten. Held-out loss on the chat model (unedited: mix 3.0679, sft-mix
1.6976): rome k 0 +0.008 / +0.007, rome k 3 +0.026 / +0.022, grad k 0 +0.003 / +0.001, grad k 3 +0.006 /
+0.003, grad k 40 +0.007 / +0.004. Best balance on the chat model: grad k 0 (chat 0.90, para 0.40, unrelated chat
replies half unchanged, held-out +0.003) or rome k 3 (chat 0.80, para 0.63, +0.026).

| chat model | k | exact | para | chat replies | chat same | bleed | nbr KL | subj other KL | unrel KL | mix | sft |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unedited | | | | | 1.00 | | | | | 3.0679 | 1.6976 |
| rome / L8 | 0 | 1.00 | 0.30 | 0.40 | 0.00 | 0.06 | 0.91 | 0.15 | 0.018 | 3.0763 | 1.7044 |
| rome / L8 | 3 | 1.00 | 0.63 | 0.80 | 0.00 | 0.00 | 1.24 | 1.13 | 0.035 | 3.0939 | 1.7200 |
| grad kl 4 / L4 | 0 | 1.00 | 0.40 | 0.90 | 0.50 | 0.00 | 0.31 | 0.95 | 0.016 | 3.0706 | 1.6990 |
| grad kl 4 / L4 | 40 | 1.00 | 0.83 | 0.90 | 0.00 | 0.00 | 0.40 | 2.68 | 0.020 | 3.0749 | 1.7011 |
| grad kl 4 / L4 | 3 | 1.00 | 0.87 | 0.90 | 0.00 | 0.00 | 0.30 | 1.82 | 0.021 | 3.0742 | 1.7006 |


## Sparse patches

A dense ROME write changes nearly every integer of the cube (4.9 M of 4.9 M for 10 facts). `--sparse` (rome;
`edit/core.py sparse_solve`) restricts it: `mag:f` keeps the largest fraction f of |dC| (plain magnitude pruning
of the solved write); `cols:N` keeps the N pair columns where the facts' subject keys are largest and re-solves the
least-squares write on them (the optimum under that sparsity; `scols:N` ranks the columns by |S^-1 k|, the
direction ROME's update writes); `rows:N` keeps the N output dimensions where the residual is largest (the rows
of the least-squares problem are independent, so the kept rows are already optimal); specs combine
(`cols:256,rows:256`). The 10 counterfacts, rome / layer 8 / subject, plain (k 0) and with 3 training prompts
(k 3) (`edit/run_sparse.py`, `runs/fact-edit/sparse.jsonl`; unedited mix 2.8129; changed = int16 masters changed
of 4.9 M, resc = rows rescaled of 768, MB = the delta file; subj other kept = the edited countries' language /
continent facts kept, of 7):

| patch | k | changed | resc | MB | exact | exact p | para | bleed | nbr same | nbr pref | nbr KL | subj other kept | unrel KL | mix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0 | 4.91 M | 1 | 9.0 | 1.00 | 0.86 | 0.33 | 0.00 | 0.00 | 0.50 | 1.42 | 0.57 | 0.009 | 2.8183 |
| mag:0.5 | 0 | 2.46 M | 1 | 5.9 | 1.00 | 0.70 | 0.33 | 0.00 | 0.00 | 0.56 | 1.23 | 0.71 | 0.008 | 2.8182 |
| mag:0.2 | 0 | 0.99 M | 1 | 2.9 | 0.10 | 0.06 | 0.07 | 0.00 | 0.06 | 0.56 | 0.51 | 1.00 | 0.008 | 2.8171 |
| mag:0.05 | 0 | 0.25 M | 1 | 0.9 | 0.00 | 0.01 | 0.00 | 0.00 | 0.25 | 0.50 | 0.12 | 0.86 | 0.005 | 2.8153 |
| mag:0.01 | 0 | 0.05 M | 1 | 0.2 | 0.00 | 0.01 | 0.00 | 0.00 | 0.44 | 0.44 | 0.02 | 1.00 | 0.004 | 2.8139 |
| mag:0.002 | 0 | 0.02 M | 1 | 0.1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.88 | 0.44 | 0.01 | 1.00 | 0.002 | 2.8130 |
| cols:64 | 0 | 4.91 M | 767 | 11.7 | 0.90 | 0.31 | 0.20 | 0.06 | 0.19 | 0.56 | 0.80 | 0.14 | 0.050 | 2.8880 |
| cols:256 | 0 | 4.48 M | 697 | 10.1 | 1.00 | 0.87 | 0.33 | 0.00 | 0.12 | 0.44 | 1.12 | 0.43 | 0.019 | 2.8269 |
| cols:1024 | 0 | 1.01 M | 42 | 3.2 | 1.00 | 0.86 | 0.30 | 0.00 | 0.06 | 0.44 | 1.14 | 0.43 | 0.010 | 2.8178 |
| scols:64 | 0 | 4.91 M | 767 | 11.8 | 1.00 | 0.72 | 0.17 | 0.00 | 0.12 | 0.50 | 0.96 | 0.43 | 0.071 | 2.9100 |
| scols:256 | 0 | 4.87 M | 760 | 11.3 | 1.00 | 0.81 | 0.23 | 0.00 | 0.06 | 0.62 | 1.20 | 0.71 | 0.027 | 2.8369 |
| scols:1024 | 0 | 2.24 M | 272 | 5.8 | 1.00 | 0.86 | 0.33 | 0.00 | 0.06 | 0.56 | 1.28 | 0.57 | 0.011 | 2.8206 |
| rows:64 | 0 | 0.41 M | 1 | 0.8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.38 | 0.50 | 0.08 | 0.86 | 0.004 | 2.8137 |
| rows:256 | 0 | 1.64 M | 1 | 3.1 | 0.00 | 0.01 | 0.00 | 0.00 | 0.12 | 0.56 | 0.55 | 0.86 | 0.005 | 2.8157 |
| cols:256,rows:256 | 0 | 1.58 M | 246 | 3.8 | 0.00 | 0.01 | 0.00 | 0.00 | 0.19 | 0.56 | 0.51 | 0.86 | 0.010 | 2.8193 |
| dense | 3 | 4.91 M | 6 | 9.2 | 1.00 | 0.88 | 0.67 | 0.00 | 0.00 | 0.56 | 1.32 | 0.57 | 0.019 | 2.8295 |
| mag:0.5 | 3 | 2.47 M | 6 | 6.1 | 1.00 | 0.69 | 0.60 | 0.00 | 0.00 | 0.56 | 1.06 | 0.71 | 0.019 | 2.8285 |
| mag:0.2 | 3 | 1.01 M | 6 | 3.0 | 0.00 | 0.05 | 0.07 | 0.00 | 0.06 | 0.56 | 0.42 | 0.86 | 0.019 | 2.8245 |
| mag:0.05 | 3 | 0.28 M | 6 | 1.0 | 0.00 | 0.01 | 0.00 | 0.00 | 0.31 | 0.50 | 0.09 | 0.86 | 0.010 | 2.8186 |
| mag:0.01 | 3 | 0.08 M | 6 | 0.3 | 0.00 | 0.01 | 0.00 | 0.00 | 0.31 | 0.44 | 0.02 | 0.86 | 0.006 | 2.8149 |
| mag:0.002 | 3 | 0.05 M | 6 | 0.1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.81 | 0.38 | 0.00 | 1.00 | 0.003 | 2.8136 |
| cols:64 | 3 | 4.91 M | 768 | 11.9 | 0.20 | 0.03 | 0.03 | 0.00 | 0.00 | 0.31 | 1.52 | 0.00 | 0.709 | 3.9182 |
| cols:256 | 3 | 4.91 M | 768 | 11.7 | 1.00 | 0.45 | 0.37 | 0.00 | 0.12 | 0.38 | 0.63 | 0.14 | 0.076 | 2.9004 |
| cols:1024 | 3 | 3.22 M | 454 | 7.6 | 1.00 | 0.84 | 0.63 | 0.00 | 0.00 | 0.50 | 0.93 | 0.43 | 0.020 | 2.8318 |
| scols:64 | 3 | 4.91 M | 768 | 11.9 | 0.70 | 0.13 | 0.23 | 0.06 | 0.00 | 0.44 | 1.15 | 0.14 | 1.145 | 4.2248 |
| scols:256 | 3 | 4.91 M | 768 | 11.7 | 1.00 | 0.83 | 0.50 | 0.00 | 0.06 | 0.62 | 1.25 | 0.43 | 0.067 | 2.9161 |
| scols:1024 | 3 | 4.27 M | 648 | 9.9 | 1.00 | 0.88 | 0.67 | 0.00 | 0.00 | 0.44 | 1.27 | 0.43 | 0.025 | 2.8367 |
| rows:64 | 3 | 0.41 M | 2 | 0.8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.31 | 0.44 | 0.05 | 0.86 | 0.005 | 2.8148 |
| rows:256 | 3 | 1.64 M | 5 | 3.1 | 0.00 | 0.02 | 0.00 | 0.00 | 0.06 | 0.50 | 0.39 | 0.86 | 0.009 | 2.8196 |
| cols:256,rows:256 | 3 | 1.64 M | 256 | 4.1 | 0.00 | 0.01 | 0.00 | 0.00 | 0.44 | 0.44 | 0.30 | 0.71 | 0.040 | 2.8435 |

**Do sparse patches keep the edit while moving neighbors less? Not in a useful way.** Patches that keep the edit
without hurting the text (exact 1.0, held-out within +0.006 of dense) still move the neighbor capital prompts by
0.9-1.3 nats (dense: 1.3-1.4); the two that keep it with less neighbor KL (cols:256 at k 3: 0.63, cols:64 at
k 0: 0.80) are the ones that rescaled every row and pay +0.08-0.09 held-out and lose the edited subjects' other
facts (1 of 7 kept); the patches that move neighbors little (KL <= 0.5) have lost the edit (exact <= 0.1). The
neighbor shift is part of how the edit works (the "The capital of X is" wording itself moves, see the previous
section).

- **Magnitude pruning** keeps the edit at 50 % of the entries (exact p 0.86 -> 0.70, para unchanged, neighbor KL
  1.42 -> 1.23, the edited subjects' other facts kept 4 -> 5 of 7) and loses it at 20 % (exact 0.10 / 0.00).
  Half of the write's entries carry it; there is no small support.
- **Column re-solves** keep the edit with 256-1024 of the 6400 pair columns, but the same change on fewer weights
  is larger per weight: rows leave the int16 master range and are rescaled (requantized whole), so the integer
  patch is dense again (64-256 columns: 700-768 rows rescaled, 4.5-4.9 M integers) and the text pays (held-out
  +0.01 to +1.1, unrelated KL up to 1.1). At **1024 columns** (by |k|, k 0) the patch is sparse and as good as
  the dense one: 1.0 M integers (21 %), a 3.2 MB delta (dense 9.0), exact 1.0 (p 0.86), para 0.30, held-out
  +0.005 (dense +0.005), neighbor KL 1.14 (dense 1.42); with 3 training prompts the same 1024 columns need 454
  rescaled rows (3.2 M integers). Ranking the columns by |S^-1 k| is worse than by |k| at every size.
- **Row restriction** loses the edit even with 256 of 768 output rows: the residual the edit needs is spread
  over the residual stream.
- Sparse in real values is not sparse in stored integers: the write moves a cube weight by about one int8 step,
  and the row scales bound how far a weight can move before its row is requantized. The useful sparse patch is
  the one whose per-weight change still fits (cols:1024 here).

## Sequential edits at scale: where the cube's fact store saturates

`edit/run_sequential.py`: the 15 real counterfacts (Italy -> Paris, ...; Chile -> Vienna, ...) first, then
generated made-up countries -> made-up cities, written by rome / layer 8 / subject in batches of 10, each batch on
top of the previous ones (its v* optimized on the model as edited so far; headroom 7/8), evaluated after 10, 30,
100 and 300 edits (1000 was not run). `+keys` keeps the earlier batches' keys in the solve: their K^T K is added to
the normal matrix, so a new write leaves the old keys' outputs as they are (MEMIT's C0 term, extended to the
edits). Generated subjects end in distinct vocabulary word pieces ("Miquaadmin", "Chelomphants"), so every
fact has its own key token; `shared-suffix` is a first generator whose names end in 10 common suffixes ("-ia",
"-land", ...: many subjects share the key token). Retention = exact success of every earlier edit (all of them up
to 300); real / gen = of the 15 real counterfacts / of the generated ones; last = the batch just written;
`runs/fact-edit/sequential.jsonl`, `sequential_shared.jsonl` (unedited held-out: mix 2.8129, sft 1.9794):

| config | edits | retention | real | gen | last | para | bleed | nbr pref | nbr KL | subj other kept | unrel KL | mix | sft | rows rescaled | e growth | write s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L8 | 10 | 1.00 | 10/10 | - | 1.0 | 0.33 | 0.00 | 0.50 | 1.42 | 0.57 | 0.009 | 2.8183 | 1.9853 | 1 | 1.14 | 9 |
| L8 | 30 | 0.73 | 15/15 | 7/15 | 0.7 | 0.20 | 0.00 | 0.44 | 1.59 | 0.44 | 0.013 | 2.8261 | 1.9936 | 3 | 1.26 | 15 |
| L8 | 100 | 0.22 | 15/15 | 7/85 | 0.6 | 0.05 | 0.00 | 1.00 | 1.37 | 0.56 | 0.043 | 2.8475 | 2.0127 | 75 | 1.69 | 60 |
| L8 | 300 | 0.08 | 12/15 | 11/285 | 0.8 | 0.01 | 0.00 | 0.94 | 1.22 | 0.33 | 0.060 | 2.8904 | 2.0494 | 856 | 2.05 | 269 |
| L8+keys | 10 | 1.00 | 10/10 | - | 1.0 | 0.33 | 0.00 | 0.50 | 1.42 | 0.57 | 0.009 | 2.8183 | 1.9853 | 1 | 1.14 | 10 |
| L8+keys | 30 | 0.93 | 15/15 | 13/15 | 0.8 | 0.20 | 0.00 | 0.56 | 1.78 | 0.67 | 0.014 | 2.8264 | 1.9939 | 3 | 1.23 | 31 |
| L8+keys | 100 | 0.83 | 15/15 | 68/85 | 0.7 | 0.11 | 0.00 | 0.94 | 1.82 | 0.56 | 0.045 | 2.8568 | 2.0229 | 180 | 1.73 | 92 |
| L8+keys | 300 | 0.67 | 15/15 | 185/285 | 0.9 | 0.04 | 0.00 | 0.94 | 1.53 | 0.33 | 0.105 | 2.9736 | 2.1335 | 2012 | 2.50 | 164 |
| L8 shared-suffix | 10 | 1.00 | 10/10 | - | 1.0 | 0.33 | 0.00 | 0.50 | 1.42 | 0.57 | 0.009 | 2.8183 | 1.9853 | 1 | 1.14 | 3 |
| L8 shared-suffix | 30 | 0.87 | 14/15 | 12/15 | 1.0 | 0.19 | 0.00 | 0.56 | 1.83 | 0.44 | 0.016 | 2.8258 | 1.9933 | 6 | 1.26 | 10 |
| L8 shared-suffix | 100 | 0.27 | 14/15 | 13/85 | 1.0 | 0.04 | 0.00 | 0.75 | 1.10 | 0.56 | 0.021 | 2.8375 | 2.0048 | 21 | 1.47 | 105 |
| L8 shared-suffix | 300 | 0.07 | 10/15 | 10/285 | 0.9 | 0.00 | 0.00 | 0.94 | 0.71 | 0.67 | 0.038 | 2.8541 | 2.0192 | 205 | 1.73 | 170 |
| L8+keys shared-suffix | 10 | 1.00 | 10/10 | - | 1.0 | 0.33 | 0.00 | 0.50 | 1.42 | 0.57 | 0.009 | 2.8183 | 1.9853 | 1 | 1.14 | 9 |
| L8+keys shared-suffix | 30 | 1.00 | 15/15 | 15/15 | 1.0 | 0.17 | 0.00 | 0.56 | 1.74 | 0.44 | 0.017 | 2.8271 | 1.9942 | 3 | 1.25 | 15 |
| L8+keys shared-suffix | 100 | 0.93 | 15/15 | 78/85 | 1.0 | 0.07 | 0.00 | 0.75 | 1.53 | 0.33 | 0.057 | 2.8725 | 2.0391 | 463 | 1.91 | 58 |

(rows rescaled: row rescalings summed over the writes; e growth: the largest row scale relative to the unedited
one. The 300-edit `+keys` write kept running towards 1000 and was stopped there.)

**Takeaway.** A plain sequential store saturates early: 30 edits keep 73 %, 100 keep 22 %, 300 keep 8 %, and even
the batch just written succeeds only 60-80 % past 30 edits. Keeping the earlier keys in the solve (`+keys`) is
what raises capacity: 93 % at 30, 83 % at 100, **67 % at 300**, every real counterfact kept. The two failure
modes are the keys and the integers. Facts compete for the same pair columns: the real countries' keys are
distinct and survive in both configurations (15 / 15 to 100 edits) while the made-up subjects, whose keys are
generic word-piece codes, are overwritten by later batches (plain: 7 of 85 kept at 100); with shared key tokens
the plain store loses them the same way (13 of 85) and `+keys` keeps 78 of 85. And the int16 masters run out
of range: each write pushes rows past +-32512, the row scale grows (x1.7 at 100 edits, x2.0-2.5 at 300; 856-2012
rescalings) and every rescale requantizes the row, so earlier writes lose precision and new ones get coarser.
The cost is in the text: held-out +0.08 (plain) / +0.16 (`+keys`) on data/mix at 300 edits, unrelated KL
0.06 / 0.10; `+keys` holds the old edits at the price of the text, since its solve protects edit keys, not text
keys. Neighbor bleed stays 0 throughout; the neighbors' true-capital preference rises (0.38 -> 0.94), the
"capital wording" shift of the prompts section accumulating. Spreading over layers 4, 6, 8 was not run in the
time (the 10- and 50-fact results of the v3 section show no gain from it at one batch).

## CounterFact

CounterFact (Meng et al. 2022; `data/counterfact/counterfact.json` from rome.baulab.info, 21,919 records) with
`edit/counterfact.py`: each record's rewrite (e.g. "The mother tongue of Danielle Darrieux is" French -> English)
written by rome at the subject's last token, layer 8, **one record at a time on the unedited model** (ROME's
protocol), and scored on the exact integer model with the dataset's own prompts: ES / PS = rewrite / paraphrase
prompts with p(new) > p(true), NS = neighborhood prompts (other subjects with the same true object) with p(true) >
p(new), EM / PM / NM the mean probability differences, S = harmonic mean of ES, PS, NS; p = the target's
per-token geometric-mean probability (teacher-forced; ROME compares mean token NLLs, the same order). Variants:
`plain` (the rewrite prompt only) and `prefix` (+ 10 text prefixes of 8 tokens from data/mix before the rewrite
prompt, ROME's context templates). The run was cut for time: the first 60 (plain) / 39 (prefix) of 100 evenly
spaced records (case ids 0-13062, 26 relations), `runs/fact-edit/counterfact.jsonl`; `rel` and `rel+prefix`
(other templates of the same relation as training prompts) are implemented but not run.

| model / editor | records | S | ES | EM | PS | PM | NS | NM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 hybrid (114M), unedited | 60 | 35.7 | 28.3 | -1.2 | 29.2 | -1.3 | 68.7 | 1.4 |
| v3 + rome, plain | 60 | 70.3 | 100.0 | 91.4 | 55.8 | 1.8 | 67.7 | 1.3 |
| v3, unedited (the prefix run's records) | 39 | 39.3 | 33.3 | -1.3 | 32.1 | -1.4 | 66.2 | 1.5 |
| v3 + rome, plain (same 39) | 39 | 69.7 | 100.0 | 90.8 | 56.4 | 2.0 | 65.4 | 1.5 |
| v3 + rome, prefix (same 39) | 39 | **77.3** | 100.0 | 91.1 | **73.1** | 12.5 | 66.2 | 1.5 |

How much the unedited model knows: on the rewrite prompt it prefers the true object to the new one in 72 % of
records (ES 28.3; GPT-2 XL: 78 %, GPT-J: 84 %), and the true object's first token is its top-1 next token in 0 of
60 (its greedy continuations are "the ...", "a ..."). So the comparison is meaningful but the model's own
"knowledge" of these facts is a preference, not an answer, and its neighborhood baseline is lower (NS 66-69 vs
78 / 83).

Published numbers (CounterFact, in %; **verified** against the papers' PDFs: ROME, arXiv 2202.05262, Table 4;
MEMIT, arXiv 2210.07229, Table 2):

| model / editor | setting | S | ES | EM | PS | PM | NS | NM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 XL (1.5B), unedited | ROME Table 4, 7,500 records | 30.5 | 22.2 | -4.8 | 24.7 | -5.0 | 78.1 | 5.0 |
| GPT-2 XL + ROME | one edit at a time | 89.2 | 100.0 | 97.9 | 96.4 | 62.7 | 75.4 | 4.2 |
| GPT-2 XL + MEND | one edit at a time | 57.9 | 99.1 | 70.9 | 65.4 | 12.2 | 37.9 | -11.6 |
| GPT-2 XL + FT+L | one edit at a time | 66.9 | 99.1 | 91.5 | 48.7 | 28.9 | 70.3 | 3.5 |
| GPT-J (6B), unedited | ROME Table 4, 2,000 records | 23.6 | 16.3 | -7.2 | 18.6 | -7.4 | 83.0 | 7.3 |
| GPT-J + ROME | one edit at a time | 91.5 | 99.9 | 99.4 | 99.1 | 74.1 | 78.9 | 5.2 |
| GPT-J, unedited | MEMIT Table 2 | 22.4 | 15.2 | | 17.7 | | 83.5 | |
| GPT-J + ROME | 10,000 edits, one after another | 50.3 | 50.2 | | 50.4 | | 50.2 | |
| GPT-J + MEMIT | 10,000 edits at once | 85.8 | 98.9 | | 88.6 | | 73.7 | |

**Takeaway.** On CounterFact's own prompts the integer hybrid's rome writes are fully effective (ES 100, EM 91,
GPT-2 XL + ROME: 100 / 97.9) and leave the neighborhood exactly where the unedited model has it (NS 65-68 vs
66-69 unedited; ROME on GPT-2 XL loses 2.7 points, on GPT-J 4.1). Generalization is the gap: paraphrase score
56 (plain) and 73 with ROME's own prefix augmentation, vs 96.4 / 99.1 for ROME on the 13-50x larger models;
CounterFact's paraphrases are a random sentence followed by another phrasing, and the prefixes target exactly
that. The 114M model's edit therefore reaches about three quarters of ROME's paraphrase generalization with no
specificity cost, on a subset of 39-60 records (one seed; the 95 % interval on PS is roughly +-10).

## Related work

- ROME (Meng et al. 2022, "Locating and Editing Factual Associations in GPT", arXiv 2202.05262): causal tracing
  locates factual recall in mid-layer MLPs at the subject's last token; a rank-one update C += (v* - W k) (S^-1 k)^T
  / (k^T S^-1 k) with S the key covariance. Our closed form with one fact and one key is that update.
- MEMIT (Meng et al. 2023, "Mass-Editing Memory in a Transformer", arXiv 2210.07229): thousands of edits at once,
  dW = R K^T (C0 + K K^T)^-1 over several layers, the residual spread across them; our `rome` with several facts /
  layers follows it.
- The associative-memory view: an MLP / FFN as a key-value memory (Geva et al. 2021, "Transformer Feed-Forward
  Layers Are Key-Value Memories"), the linear associative memory and its optimal (pseudo-inverse) form (Kohonen
  1972; Anderson 1972), the delta rule / Widrow-Hoff as its online learning rule, and fast-weight / linear
  attention memories (Schlag et al. 2021, "Linear Transformers Are Secretly Fast Weight Programmers"). The triadic
  cube is such a memory addressed by the outer product of two codes (triadic/README.md; continual writes of new
  text without forgetting: triadic/continual.py, sections 17 and 19; pruning facts from the cube: section 39).
- Knowledge editing evaluations (CounterFact, zsRE) score efficacy, paraphrase generalization and neighborhood
  specificity, as the columns here; known failure modes: low generalization of single-prompt edits and bleed into
  related subjects (e.g. Hase et al. 2023, "Does Localization Inform Editing?"; Cohen et al. 2023, "Evaluating the
  Ripple Effects of Knowledge Editing").

## Next

A model that knows facts (more data or a fact-rich corpus) should have subject -> attribute circuits and more
distinct subject codes; then subject-keyed writes (ROME's setting) are the test that matters. Within this model:
keys taken at the subject through a learned projection (a separate edit memory, as MEMIT-style side memories or
GRACE's codebooks) would avoid the shared "... is" key.
