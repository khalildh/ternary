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
