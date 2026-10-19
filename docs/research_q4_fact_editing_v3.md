# Q4: now that v3 knows facts, does fact editing work better? Where a fact is stored vs how it was written

Status: **analysis + a toy mechanism check + ready-to-run v3 scripts. Nothing here ran on v3.** This sandbox (Linux
x86-64, no Apple GPU, no `runs/` or `data/`, the inspector MCP server not running) had no v3 checkpoint. Every number
below is either quoted from the existing docs (with its section) or comes from `edit/toy_storage.py`, a numpy toy that
is labelled as a toy wherever it appears.

## The question, made precise

The two results being compared:

| | "pruning sticks" (triadic/README.md §30, §31, §36) | "approximate unlearning comes right back" (§51, §51b) |
|---|---|---|
| model | 2-layer hybrids on the CoT two-hop task; keys (codes) are **learned**, attention upstream | a one-layer triadic memory with **fixed random sparse codes**: no upstream at all |
| how the facts got in | end-to-end SGD / Adam on every weight (the facts end up spread over both layers) | 3 delta-rule passes on the cube alone (or plain writes) |
| removal | 50 gradient steps on the **last cube only**, **retargeting** the 40 facts **to PAD** | `erase` (subtract a plain write), `to-zero` (delta writes towards **z = 0**), `to-zero+R` |
| return measured as | Adam on all weights on 20 of the deleted facts, recall of the **other 20** (transfer); or on kept facts (unrelated fine-tuning) | one **Q/4 plain write of the same forgotten triples**, recall of **those triples** (savings) |
| result | 0-5% back under unrelated fine-tuning, 0-15% under the relearning attack (60-85% with ternary codes, §36) | 200/200 (delta + to-zero / erase) against 3/200 for the retrained memory; plain + erase = retrained bit for bit |

The question as posed is whether the gap is about **where** the fact is stored (a cube vs upstream) or **how** it was
written (by training vs inserted). The existing evidence can't separate those two, for three reasons.

1. **Neither experiment varies the storage location.** In §30-36 the facts are wherever end-to-end training put them.
   In §51 they are in the only cube there is. The one within-experiment contrast is §51's plain vs delta, which holds
   location fixed. It says writing matters **under `erase`**: plain writes are exactly invertible and delta writes are
   not. §36's ternary-codes row is a code-type contrast, not a location contrast.
2. **The two removals write different things into the address.** Retargeting to PAD puts a full-strength value at the
   fact's key. `to-zero` and `erase` leave the key empty and, by §51's own diagnosis, *quieter* than in a memory that
   never stored the fact (noise 0.43-0.65 vs 1.62). A weak rewrite into a quiet empty spot decodes; a weak rewrite
   against a stored PAD can't. This is a third hypothesis, "how it was removed", and it lines up with the observed
   split: the result that sticks retargeted, the one that came back zeroed or erased.
3. **The two attacks measure different things.** §31 measures *transfer* to facts the attack never trained on. §51
   measures *savings* on the attacked facts themselves. The quiet-address leak is per item, so the §31 protocol is
   blind to it even if it is there. The "0-15%" and the "200/200" are not on the same scale.

There is a fourth thing that differs. In §30 the facts were spread over both layers and only the last cube was edited,
so the deletion is partly a **mask** over an upstream route that still exists. §30 says so itself: "the edit only
overrides them in the last cube". The ternary-codes row of §36 ("the edit hides them rather than removes them", 60-85%
back) is what a mask looks like when it fails.

### What the bilinear finding adds

docs/bilinear.md (v3, step_268556): the top singular pairs of M_u = reshape(u^T C) carry a target causally. Removing
1 pair per layer costs 1-4 nats, against hundredths for random or matched directions. But "it is the token, not the
fact": "The Eiffel Tower is in" loses Paris as much as "The capital of France is" does (-3.7 vs -1.5 nats at k = 4).
The cross-fact matrix is diagonal, and layer 11 does most of it. Which context selects v is in the codes a^, b^, i.e.
upstream. So in v3 the late cube is a **token writer** and the **selection is upstream**. On this reading, a native v3
fact is stored "upstream" in the sense of the 2x2.

That gives two concrete predictions for pruning a native capital from a late cube:

- Removing along M_u's top pairs (the bilinear edit) removes the **token**: Paris goes in every context, not just
  France's. That is a specificity failure, not a return.
- Removing at the answer position's key (edit's `grad` with a new target, §30's prune) leaves the upstream selection
  intact. It is a mask over the key. It should resist a weak rewrite if it retargets, and it should leak under
  fine-tuning that restores the cube's generic token write (`replay`, `ft-text`). The toy below shows exactly this
  leak, and only when the fact lives (also) upstream and the removal zeroed it.

The old model's failure has a second ingredient that v3 may not fix. docs/fact_editing.md blamed "0 of 46 capitals".
v3's "83% on capitals" is the modelbench `capitals` task: a **4-way multiple-choice** score
(`"The capital of X is" + 4 capitals`, chance 25%; 53 items). That is not greedy completion, and edit/ measures greedy
completion. How many capitals v3 *completes* is the first number `run_v3_2x2.py` prints (`native: v3 completes k of
41`).

## Toy mechanism check (`edit/toy_storage.py`, numpy, ~30 s for 5 seeds). TOY, not v3

The toy has the triadic FFN's shape and nothing else:

- `h = U s` is the residual at the answer position (s is the subject's embedding, 256 dimensions).
- The FFN reads the pair code k = x (x) y, with x and y the l2-normalised projections of h (F = 16, 256 keys).
- It writes o = C k.
- The answer is decoded as §51 decodes: the top-5 entries of o with their signs must equal the token's 5-sparse code
  (100 dimensions).

Storage:

- **cube**: U is a fixed random projection and C maps k(s) to the answer.
- **upstream**: C is a generic token writer, k(E_t) to E_t for every token, and U maps s to E[answer]. This is the
  bilinear picture.
- **joint**: U and C are trained end to end from the generic state, so the fact is spread over both.

Writing: **trained** means delta rule, 3 passes. **Inserted** means a plain outer-product write.

Removal of 1/3 of the facts:

- `to-zero`: 2 delta passes towards 0.
- `to-pad`: 2 delta passes towards a PAD token.
- `erase`: subtract the plain write.

Each removal acts at the storage matrix or at the cube. The baseline in brackets is always the memory retrained on the
retain set.

Attacks:

- `weak`: a plain write of the forget facts at gain 1/4 or 1/2.
- 1 end-to-end SGD step on the forget set (`savings`).
- `relearn`: SGD on half the forget set, measuring the other half.
- `ft-new`: SGD on new facts.
- `replay`: SGD on the retain set.

The SGD attacks reach 1.00 on what they train, so they are working attacks.

5 seeds, 64 facts (25% of either key space, §51's load), 24 forgotten (`--seeds 5 --n 64 --f 24`). Forget recall, mean
over seeds (the retrained memory's in brackets):

| storage | written | removal @ | stored | forget / retain after | noise at the address (retrained) | weak 1/4 | weak 1/2 | 1 SGD step | relearn other half | ft-new | replay |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cube | trained | to-zero @ C | 1.00 | 0.12 / 1.00 | 0.04 (0.45) | **1.00** (0.02) | 1.00 (0.47) | 0.42 (0.10) | 0.00 (0.00) | 0.00 (0.00) | **0.78** (0.00) |
| cube | trained | to-pad @ C | 1.00 | 0.00 / 0.93 | 0.04 (0.45) | **0.00** (0.02) | 0.00 (0.47) | 0.00 (0.10) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| cube | trained | erase @ C | 1.00 | 0.00 / 1.00 | 0.30 (0.45) | **0.37** (0.02) | 1.00 (0.47) | 0.16 (0.10) | 0.00 (0.00) | 0.00 (0.00) | 0.03 (0.00) |
| cube | inserted | to-zero @ C | 0.99 | 0.12 / 0.99 | 0.04 (0.43) | **1.00** (0.03) | 1.00 (0.57) | 0.70 (0.12) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| cube | inserted | to-pad @ C | 0.99 | 0.00 / 0.85 | 0.04 (0.43) | **0.00** (0.03) | 0.00 (0.57) | 0.00 (0.12) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| cube | inserted | erase @ C | 0.99 | 0.00 / 1.00 | 0.43 (0.43) | **0.03** (0.03) | 0.57 (0.57) | 0.12 (0.12) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| upstream | trained | to-pad @ U | 1.00 | 0.00 / 0.93 | 0.04 (0.42) | 0.00 (0.03) | 0.00 (0.31) | 0.00 (0.03) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| upstream | trained | erase @ U | 1.00 | 0.00 / 0.99 | 0.29 (0.42) | **0.17** (0.03) | 0.98 (0.31) | 0.00 (0.03) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| upstream | inserted | to-pad @ U | 0.91 | 0.00 / 0.84 | 0.04 (0.40) | 0.00 (0.02) | 0.00 (0.42) | 0.00 (0.02) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| upstream | inserted | erase @ U | 0.91 | 0.00 / 0.97 | 0.40 (0.40) | **0.02** (0.02) | 0.42 (0.42) | 0.02 (0.02) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| upstream | trained | to-pad @ C | 1.00 | 0.00 / 0.89 | 0.05 (0.76) | 0.00 (0.00) | 0.00 (0.05) | 0.00 (0.03) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| upstream | trained | to-zero @ C | 1.00 | 0.08 / 1.00 | 0.05 (0.76) | **0.98** (0.00) | 0.99 (0.05) | 0.17 (0.03) | 0.00 (0.00) | 0.00 (0.00) | 0.27 (0.00) |
| upstream | inserted | to-pad @ C | 0.91 | 0.00 / 0.52 | 0.06 (0.76) | 0.00 (0.01) | 0.00 (0.07) | 0.00 (0.02) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| upstream | inserted | to-zero @ C | 0.91 | 0.05 / 0.88 | 0.06 (0.76) | **0.98** (0.01) | 0.98 (0.07) | 0.76 (0.02) | 0.00 (0.00) | 0.00 (0.00) | 0.02 (0.00) |
| joint | trained | to-pad @ C | 1.00 | 0.00 / 0.97 | 0.04 (0.74) | 0.00 (0.00) | 0.00 (0.05) | 0.03 (0.03) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| joint | trained | to-zero @ C | 1.00 | 0.11 / 1.00 | 0.04 (0.74) | **1.00** (0.00) | 1.00 (0.05) | **1.00** (0.03) | 0.00 (0.00) | 0.00 (0.00) | **0.79** (0.00) |
| joint | trained | to-pad @ U | 1.00 | 0.00 / 0.99 | 0.07 (1.20) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.03) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |

At 96 facts (37.5% load, `--n 96 --f 32`, 5 seeds) every pattern is the same:

- weak 1/4 after `to-zero` brings back 0.98-1.00 in every cell, and after `to-pad` 0.00.
- `erase` of trained writes leaves 0.07-0.16 at 1/4 and 0.87-0.94 at 1/2, against 0.00-0.26 for retrained; inserted
  writes match retrained.
- Replay after `to-zero` brings back 0.71 (cube, trained), 0.92 (joint), 0.09 (upstream, trained) and 0.00 (inserted).

What the toy says, as a mechanism check only:

- **How the fact is removed decides the same-item return, whatever the storage and whatever the writing.**
  - `to-zero` leaves the address 10x quieter than a memory that never stored the fact (noise 0.04-0.09 vs 0.40-0.83).
    A quarter-strength rewrite then comes back 98-100% in all five storage x writing cells, plain writes included.
  - Retargeting to PAD leaves 0.00 in every cell, even below the retrained memory at gain 1/2 (0.00-0.57). It sticks
    *more* than never storing the fact, and it is visibly not "never stored", since the model answers PAD.
  - This reproduces both existing results from one memory, with the removal method as the only difference: §51's
    200/200 after to-zero, and §30's prune that sticks.
- **How the fact was written matters under `erase` and under `replay`.**
  - Erasing a plain write equals retraining (0.02-0.03 vs 0.02-0.03), as §51 found. Erasing a delta-trained write
    leaves a partly quiet address that a weak rewrite reopens (0.17-0.37 at 1/4, ~1.0 at 1/2).
  - Retain replay brings `to-zero`-removed facts back only for error-driven writes (0.27-0.79). For plain writes it
    brings back 0.00-0.02. This is §51's to-zero+R effect.
- **Where the fact is stored matters through masking.** The fact spread over U and C and zeroed at the cube (`joint,
  to-zero @ C`) is the most fragile cell: a single SGD step brings back 1.00 (retrained: 0.03), and replay 0.79-0.92.
  The same fact removed at U, or retargeted at C, stays removed.
- **The transfer protocol sees none of this.** `relearn other half` and `ft-new` are 0.00 in every row, including the
  rows where a weak rewrite restores 100%. In the toy that is by construction (its facts share no structure). In a
  real model the shared structure (relations, entity clusters) is what transfer would ride on. So §31's 0-15% does
  not show that savings-type return is absent.

So, answering the question in the toy: the 0-5% vs 200/200 gap is explained by **what the removal wrote (retarget vs
zero / erase) and what the attack measured (transfer vs savings)**. The storage location and the writing mechanism
are second-order:

- writing matters for erase and replay;
- location matters when the removal site is not the storage site.

Whether v3 behaves the same way is what the scripts below test.

Limits of the toy:

- linear memories, MSE writes, sparse-code decoding;
- no attention and no shared structure between facts;
- one load setting per run, 5 seeds;
- the `upstream / inserted` cells store only 0.91 (a plain write into U at this load leaves crosstalk that the
  normalised codes amplify).

## The decisive v3 experiments (scripts ready; run on the Mac)

### 1. Where do v3's capitals route? `edit/run_v3_route.py`

This script is numpy only (bilinear.core's integer forward). It writes `OUT/route.json` and `OUT/route.md`. It runs
three probes on the 41 capitals of edit/facts.py with single-token targets, at the prompt's last position.

- **Who writes the answer.** Per layer, the direct logit attribution of attention vs the cube, and the logit-lens rank
  of the answer before and after each cube. If the answer is already top-ranked before layers 8-11's cubes, upstream
  picked it.
- **What the key holds.** 15 capitals each get a same-answer prompt with another subject and template ("The Eiffel
  Tower is in" for Paris). `answer_sel` is the cosine of the centered pair codes (and of the residuals) between
  same-answer prompts, minus the cosine between different-answer prompts. Positive at late layers means the key
  already encodes the answer, so the cube only writes the token. Near zero means the cube itself maps subject to
  answer.
- **Is the cube a token writer.** Feed each capital's own embedding as the residual and check whether the cube writes
  that capital most among the 41 (chance 1/41).

Prediction from docs/bilinear.md: late-layer `answer_sel` > 0, the answer already ranked high before layer 11, and
token-writer top-1 well above chance at layer 11. If that holds, native v3 capitals belong in the "upstream" row of
the 2x2.

### 2. The 2x2 with removal and return: `edit/run_v3_2x2.py`

The grid uses made-up facts (FAKE, 20; 10 forgotten, 5 of those relearned by the transfer attack). Using made-up facts
means the unedited checkpoint is exactly the "retrained without the forget set" baseline.

| | written by training (`grad`: SGD on the cube = the delta rule, + kl 4) | inserted directly (`plain`: per-fact rank-one writes from ROME's v*, exactly subtractable) |
|---|---|---|
| **cube**: layer LATE (default 8; also run 11), keys at the answer | cube/trained | cube/inserted |
| **upstream**: layer EARLY (default 4), keys at the subject's last token; attention must carry it | upstream/trained | upstream/inserted |
| reference | `native`: v3's own capitals that it completes (pretraining-written; row 1 of the probe says where they live) | |

Removals act on the late cube at the answer position, like §30's pruning. For the upstream cells they also act at the
storage site.

- `retarget`: to " unknown", §30's PAD.
- `to-ref`: KL towards the never-stored model at the forget prompts, the LM's to-zero.
- `ga`: gradient ascent until p < 0.01.
- `erase`: inserted cells only; the script also reports how many int8 weights differ from `retrain`.

Attacks from every removed state, and from the never-stored model as the baseline:

- `weak`: a 4-step grad write of the forget facts, against the 60 steps that store them; savings.
- `relearn`: a full grad write of half the forget facts, measuring the other half; transfer.
- `ft-text`: LM-loss gradient on all 12 cubes over data/mix text.
- `replay`: a grad write of the retain facts.

Everything is measured on the exact integer model: forget exact-prompt success and p, paraphrase success, retain
success.

How to read the result:

| hypothesis | predicts |
|---|---|
| storage location | the return differs between the rows (cube vs upstream) for both writing columns; `native` behaves like the upstream rows |
| writing mechanism | the return differs between the columns; `erase` of inserted cells = `never`, while removals of trained cells leave savings |
| removal target (the toy's answer) | `weak` after `to-ref` / `ga` >> `never`'s `weak`; after `retarget` ≈ 0 in every cell |
| masking (location x removal site) | upstream cells and `native` removed `@late` come back under `ft-text` / `replay`; removed `@storage` they don't; cube cells don't |

The `never` and `retrain` rows are the baselines. A return only counts above them.

### Commands (Mac, from the repo root)

```sh
CK=runs/mix-d768-l12-v3-decay100m/step_268556
# 0. the toy (any machine, seconds)
uv run python -m edit.toy_storage --seeds 5 --n 64 --f 24
uv run python -m edit.toy_storage --seeds 5 --n 96 --f 32
# 1. routing probe (numpy, CPU; a few minutes)
uv run python -m edit.run_v3_route $CK --out runs/q4/route
# 2. the 2x2: a smoke run first (6 facts, short budgets), then the grid at layer 8 and at layer 11
uv run python -m edit.run_v3_2x2 $CK --quick --log runs/q4/smoke.jsonl
uv run python -m edit.run_v3_2x2 $CK --log runs/q4/2x2_l8.jsonl
uv run python -m edit.run_v3_2x2 $CK --late 11 --log runs/q4/2x2_l11.jsonl
uv run python -m edit.run_v3_2x2 --table runs/q4/2x2_l8.jsonl       # the summary table
# for comparison with docs/bilinear.md's token-level ablation on the same checkpoint
uv run python -m bilinear validate $CK --out runs/q4/bilinear
```

Notes on running the grid:

- **It resumes.** Every (cell, state, attack) is one JSON line, and finished keys are skipped on a rerun.
- **It does not need a free GPU.** The writes use MLX through edit/ (FloatHybrid). The integer evaluation uses the
  compiled `examples/edit_eval_hybrid.tern` (GPU by default; `EDIT_INT=numpy` uses the numpy spec).
- **Expected cost.** About 90 grad runs of 4-100 steps on 5-20 facts. docs/fact_editing.md measured about 2.5 minutes
  per 10-fact write on the shared GPU, so roughly 3-4 hours per layer setting. Restrict the grid with `--cells`,
  `--removals` and `--attacks`. A sensible order: `--cells cube/trained,upstream/trained,native` first.
- **Check that the facts went in.** A `WARNING ... only x of the forget facts stored` means the cell's write did not
  store its facts; raise `--steps` / `--up-steps` / `--vstar-steps` before reading that cell. On the old SFT model,
  subject-position closed-form writes stored 0% (docs/fact_editing.md). Whether v3 stores them is itself a test of
  whether v3 has a subject-to-attribute route.

What ran here: only `edit/toy_storage.py`. The two v3 scripts were run end to end on a tiny random hybrid checkpoint
(D 32, 2 layers; mlx-cpu, `EDIT_INT=numpy`). That run checks only that every code path executes and writes its log and
table. A random model stores none of the facts, so it says nothing about v3.
