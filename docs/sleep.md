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
- **Paraphrases suffer.** 0.01: the sleep set has the exact prompt and 3 training prompts per fact.

## Sleep every 10 edits

(running)
