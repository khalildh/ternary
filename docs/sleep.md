# Sleep: consolidating edited facts into new parameters

An instance of the "sleep" paradigm of Behrouz & Mirrokni, *Language Models Need Sleep: Learning to Self-Modify
and Consolidate Memories* (arXiv 2606.03979; Google Research blog, 2026-10-27), on the integer hybrid's fact store
([fact_editing.md](fact_editing.md)). The paper's model alternates **wake** (new knowledge lands in fast,
high-frequency parts) and **sleep** in two stages:
- **consolidation** ("knowledge seeding"): unlock new low-rank experts in a slower block, freeze everything else,
  and distil the model *with* its fast memory (teacher) into the model *without* it (student). The objective is
  on-policy distillation plus an RL imitation reward. Then reset the fast parameters.
- **dreaming**: self-generated training data, gradient-selected, refined with ReST-EM.

Here only consolidation is implemented, without the RL term:

| paper | here |
|---|---|
| fast memory (context, high-frequency MLPs) | layer 8's triadic cube, written by rome (edit/: one batch of 10 facts per write) |
| pre-allocated MoE experts unlocked at sleep | one zero-output layer grown right after the edit layer (`grow --plan ...,8,n,9,...`: bit-exact), its cube's 6400 pair columns split into 10 slots of 640; sleep k trains slot k only (~490k parameters), every other weight frozen |
| on-policy distillation (GKD) | KL(teacher ‖ student) of the next-token distributions, through the int8 write (straight-through): teacher continuations of the fast facts' prompts (+3 relation training prompts each), the student's own continuations (re-sampled every 50 steps), replay of 60 earlier facts, **contrast prompts** (below), 16 text windows |
| reset of the fast parameters | rome's deltas reverted: layer 8's cube is the base model's again after every sleep |
| dreaming | not implemented |

```sh
uv run python -m grow runs/mix-d768-l12-v3-decay100m/step_268556 runs/sleep-base13/step_268556 \
    --plan 0,1,2,3,4,5,6,7,8,n,9,10,11 --check 1
uv run python -m edit.run_sleep --sleep-every 30 --n 100 --stages 30 60 100       # --sleep-every 0: no sleep
```

`edit/sleep.py` (the sleep objective), `edit/run_sleep.py` (the driver: run_sequential.py's facts and measures,
`--resume` from a state saved after every write batch, `--slot-layer`, `--mu`). The measures are
run_sequential.py's (`stage_row`), on the exact integer model.

## Setup of these runs

Run in a Linux cloud container (4 x86 cores, 15 GB, no GPU), not on the Mac:
- **Model:** `base-v3/step_268556`, from the HF release.
- **Evaluation:** the integer evaluation and trainer compiled for x86-64 (`TERN_DEVICE=cpu`;
  `EDIT_EVAL_OPTS="tokens=512 rows=16"` and `heldout(batch=1)` keep them within the memory).
- **Float model:** the edit code's MLX ran on a small JAX stand-in for the `mlx.core` subset edit/ uses. MLX's
  Linux CPU build has no BLAS: 2048² matmuls at ~3 GFLOPS, ~100x slower than JAX here.
- **Held-out text:** next-small's validation documents re-encoded with base-v3's tokenizer (16k tokens; unedited
  loss 3.296). Not the docs' data/mix, so the held-out costs compare within this page, not with fact_editing.md's
  absolute values.
- **Variance:** one seed throughout; each batch is 10 facts.

The no-sleep baseline reproduces fact_editing.md's run: 10 edits 1.0 / 0.33 / bleed 0 (the same), 30 edits 0.80
(archive 0.73).

## Contrast prompts are necessary

One sleep after 10 edits (60 steps). Without contrast prompts the slot learns "capital of X → the edited city" for
every X. Contrast prompts: the same relation with 12 preserve subjects and 30 made-up countries, disjoint from the
evaluation's neighbors and from the edited facts, the teacher's answers as targets.

| 10 edits | exact | para | nbr bleed | nbr KL | subj other kept | unrel KL |
|---|---:|---:|---:|---:|---:|---:|
| no sleep (archive) | 1.0 | 0.33 | 0.00 | 1.42 | 0.57 | 0.009 |
| sleep, no contrast | 1.0 | 0.07 | 1.00 | 2.50 | 0.14 | 0.029 |
| sleep, contrast | 1.0 | 0.20 | 0.19 | 1.19 | 0.86 | 0.021 |

## Sleep every 30 edits, to 100

| edits | config | exact | real | generated | para | nbr bleed | unrel KL | held-out Δ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 30 | no sleep | 0.80 | 14/15 | 10/15 | 0.17 | 0.00 | 0.018 | +0.021 |
| 60 | sleep 30 | 0.48 | 13/15 | 16/45 | 0.04 | 0.50 | 0.050 | +0.037 |
| 100 | sleep 30 | 0.41 | 13/15 | 28/85 | 0.01 | 0.63 | 0.070 | +0.053 |
| 100 | plain (archive) | 0.22 | 15/15 | 7/85 | 0.05 | 0.00 | 0.043 | (+0.035) |
| 100 | `+keys` (archive) | 0.83 | 15/15 | 68/85 | 0.11 | 0.00 | 0.045 | (+0.044) |

Facts still correct per batch of 10 at 100 edits: 8 5 5 | 0 0 7 | 0 0 10 | 6 (| = a sleep). Each sleep's transfer:
before → after (the edited model's success on its 30 fast facts, then the student's with layer 8 reset):
0.80 → 0.73, 0.33 → 0.33, 0.40 → 0.33.

Reading:
- **Consolidation transfers almost losslessly, and what it holds stays.** Facts 1-30 were 22/30 right after their
  sleep and 18/30 after 70 more edits and two more sleeps.
- **A sleep can only rescue what the fast store still holds.** Rome's plain sequential store loses made-up facts
  within a batch or two (archive: 7 of 15 kept at 30 edits). So each sleep mostly captured the last batch before
  it. The zeros are that fast forgetting, not the slots interfering: the generated facts' retention rose from 8 %
  (plain) to 33 %, but stays below `+keys`'s 80 %.
- **The distilled writes are less specific than rome's.** Bleed 0.63 and unrelated KL 0.07 against 0 and 0.043.
  rome's solve weighs the change by the text keys' second moment; a KL on a few dozen contrast prompts and 16 text
  windows constrains much less.
- **Paraphrases are low** (0.01 at 100 edits), but so are plain editing's at this scale (0.05 at 100; 0.07 at 60
  on this setup): rome's paraphrase transfer (0.33 at 10 edits) fades as edits accumulate, sleep or not.

## Sleep every 10 edits, and the locality term

The fix the above points to is the paper's own rule: consolidate before the fast block is overwritten. Sleeping
after every write batch means the cube never holds more than 10 facts. `--mu 10` adds rome's locality term to the
sleep objective: the energy the slot adds to the residual stream over text, `E ||Δx||² / E ||x||²`. It is exact
from the slot layer's pair-code second moment over 8k text tokens (`sleep.text_stats`), so 1 % relative energy costs
0.1 nats. 60 steps per sleep.

| edits | config | exact | real | generated | para | nbr bleed | subj other kept | unrel KL |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 30 | no sleep | 0.80 | 14/15 | 10/15 | 0.17 | 0.00 | 0.33 | 0.018 |
| 30 | sleep 10 | 0.77 | 12/15 | 11/15 | 0.12 | 0.31 | 0.33 | 0.054 |
| 30 | sleep 10, mu 10 | 0.73 | 12/15 | 10/15 | 0.03 | 0.31 | 0.78 | 0.041 |
| 60 | no sleep | 0.43 | 15/15 | 11/45 | 0.07 | 0.00 | 0.33 | 0.025 |
| 60 | sleep 30 | 0.48 | 13/15 | 16/45 | 0.04 | 0.50 | 0.33 | 0.050 |
| 60 | sleep 10 | 0.60 | 11/15 | 25/45 | 0.09 | 0.25 | 0.44 | 0.103 |
| 60 | sleep 10, mu 10 | 0.67 | 11/15 | 29/45 | 0.06 | 0.19 | 0.67 | 0.083 |

Facts correct per batch at 60 edits: no sleep: 10 5 0 0 2 9; sleep 10: 7 6 4 5 5 9; with mu 10: 7 6 4 6 8 9
(sleep 30: 9 4 6 0 1 9).
Transfer per sleep (before → after): sleep 10: 1.0→1.0, 0.9→0.9, 0.8→0.7, 0.8→0.6, 0.8→0.8, 0.8→0.9; with mu 10:
1.0→1.0, 0.8→0.7, 0.9→0.8, 0.8→0.8, 0.9→0.8, 0.9→0.9.

Held-out loss (16k tokens; unedited 3.296), the change:

| edits | no sleep | sleep 30 | sleep 10 | sleep 10, mu 10 |
|---:|---:|---:|---:|---:|
| 30 | +0.021 | | +0.040 | +0.018 |
| 60 | +0.034 | +0.037 | +0.084 | +0.042 |
| 100 | | +0.053 | | |

At 60 edits, sleeping after every batch with the locality term keeps 29 of 45 made-up facts against no sleep's 11,
at about the held-out cost of no sleep (+0.042 vs +0.034), but 3x its unrelated-prompt KL (0.083 vs 0.025) and with
bleed (0.19 vs 0).

## Dreaming

The paper's second stage (REM): the model writes its own training data about what it just learned, the most useful
samples are selected, and the sleep trains on them. In the paper it is what serves knowledge incorporation and
few-shot learning; its continual-learning and long-context results use consolidation alone (its section 4.1). Here
it was meant to target paraphrases (low in every run above). `--dream M` (`sleep.dream`):

1. **Dreams.** The teacher samples M continuations (24 tokens, temperature 0.8) per fast fact. `free` seeds are
   open prompts about the subject ("Facts about X:", "A travel guide to X.", ...: the answer is not in the prompt).
   `recall` seeds are relation phrasings 3-12 (the teacher's sampled answer and what follows).
2. **Selection.** Each dream's score is its first-order influence at the slot's start: its KL gradient's alignment
   with the gradient of the fast facts' loss on relation phrasings 20-29 (disjoint from the sleep set, the recall
   seeds and the evaluation's paraphrases). The top 3 per fact and 2 random ones are kept. This replaces the paper's
   reward (a fine-tuned copy per dream, kept if the task improves; ReST-EM), which costs a fine-tune per candidate.
3. **Training.** KL on the kept dreams' continuations joins the sleep objective (a third of a minibatch per step).

**What the dreams contain.** The 114M teacher's free dreams never state an edited fact: 0 of 40 at the first sleep
("Germany is a small country in the country of Russia. Its capital, the province of Lodzin, ..." for Germany ->
Madrid). Rome's edit fires on near-template prompts, so free text has nothing to propagate. Recall dreams state the
target in 19-34 of 40-80 ("Paris, the capital of Paris. More specifically, Paris is the capital of Italy, ..."),
and the selection enriches them: 17 of 32 kept (53 %) against 24 % of all, 26 of 32 with recall seeds only.

| 60 edits, sleep 10, mu 10 | exact | generated | para | nbr bleed | subj other kept | unrel KL |
|---|---:|---:|---:|---:|---:|---:|
| 3 fixed phrasings (above) | 0.67 | 29/45 | 0.06 | 0.19 | 0.67 | 0.083 |
| + recall dreams (8 per fact, 5 kept) | 0.60 | 27/45 | 0.06 | 0.44 | 0.56 | 0.082 |
| 13 fixed phrasings, no dreams | 0.50 | 21/45 | 0.04 | 0.19 | 0.56 | 0.069 |
| no sleep | 0.43 | 11/45 | 0.07 | 0.00 | 0.33 | 0.025 |

Held-out Δ at 60 edits: 3 phrasings +0.042, dreams +0.053, 13 phrasings +0.040 (no sleep +0.034).

At 30 edits (exact / para / bleed / unrel KL): 3 phrasings 0.73 / 0.03 / 0.31 / 0.041, dreams 0.77 / 0.06 / 0.25 /
0.044, 13 phrasings 0.70 / 0.07 / 0.31 / 0.039: within one seed's noise.

**Dreaming does not help here.** Paraphrases stay at 0.04-0.07 in every configuration, no sleep included, and the
recall dreams more than double the bleed at 60 edits (0.44 against 0.19): they tie the edited city to loose "capital"
text ("Paris is the capital of Italy, but the capital of Paris is also ..."), which leaks to other countries. More
fixed phrasings do not help either (the control: 0.50 exact, 0.04 para). So the bottleneck for paraphrases is not
the sleep's data. The slot reads layer 9's pair codes, and a phrasing it was not trained on gives the subject
different codes there; what the edit and the slot both lack is a subject representation shared across phrasings,
which more data at the slot cannot create.

Why the paper's dreaming works and this does not: its dreams come from 1-8B models that can restate and reason
about a passage, and its knowledge-incorporation task trains on the passage's own text. Here the teacher is a 114M
model whose new fact exists only as a rank-limited edit that fires on near-template prompts: its free dreams never
mention the fact (0/40), and its recall dreams restate it in the template contexts the sleep set already covers.
The RL imitation term was not tried; it aligns the student's sampling with the teacher's, which transfer already
does nearly losslessly here (each sleep keeps 7-10 of 10).

## What it implies

- **Consolidation works as a transfer.** Distilling the edited model into ~490k fresh parameters, then resetting
  the edit layer, keeps what the edited model knew (each sleep loses 0-2 of 10 facts), and the consolidated facts stay.
  With a sleep after every batch, retention no longer decays with a fact's age (7 6 4 6 8 9). Plain editing keeps
  the newest batch and loses the made-up facts within a batch or two.
- **It does not beat the best existing fast store yet.** `+keys` keeps 0.93 at 30 and 0.83 at 100 with no bleed.
  Its closed-form solve keeps the earlier edits' keys in the normal matrix: a sleep is a second, slower way to buy
  the same protection, so far at a higher cost in specificity.
- **The cost is specificity.** Every slot reads every token (the triadic FFN's codes are dense, ~2 % exact zeros:
  next_pretraining.md), so every slot changes every prompt a little. Unrelated KL grows with the number of slots
  (0.054 at 3, 0.103 at 6); the locality term slows it (0.041, 0.083) and halves the held-out cost (+0.042 against
  +0.084 at 60). The paper's slots are MoE experts
  behind a router: a slot that fires only where its knowledge applies is what this design lacks, and the strongest
  argument from these runs for the router of next_pretraining.md's "Mixture of experts".
- **Contrast prompts are necessary but limited.** Without them the slot learns the relation, not the facts. With
  them, bleed falls to 0.19-0.31, but they are a handful of subjects against a key space the slot cannot tell apart.
- **Paraphrases are not a sleep problem, and dreaming does not fix them.** Every configuration, plain editing
  included, is at 0.04-0.09 by 60 edits; neither model-generated dreams nor 13 fixed phrasings raise it, and dreams
  add bleed. The limit is where facts are stored (phrasing-specific pair codes), not the sleep's data.

## Next

- Sleep every batch with a closed-form consolidation: solve the slot's write in rome's form (the teacher's outputs
  at the fast facts' keys as targets, the text keys' moment and the earlier slots' keys in the normal matrix),
  instead of KL by gradient. Likely more specific and far cheaper than 60 KL steps.
- Routed slots: a slot that reads only the tokens whose keys it was written for (a gate on the slot's columns, as
  the "dense -> experts by partition" table, or real MoE experts).
- Dreaming with a stronger teacher: dreams generated by a larger model (or the chat model) about the fact, and
  edits keyed to a subject representation shared across phrasings (an earlier layer, or the subject's own tokens),
  so that a paraphrase reaches the same slot.
- The paper's RL imitation term: not tried.
- On the Mac: the same runs at 300 edits (`python -m edit.run_sleep --sleep-every 10 --n 300 --slots 30`), and
  more than one seed.
