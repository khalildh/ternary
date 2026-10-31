# The long-context phase of the next pretraining (runs/next6): plan

**Status: step 0 built, the stages not started (2026-10-26).** Written 2026-10-21, with `runs/next6` at step ~46,800
of 317,449 (15 %), as the plan for training `runs/next6` (docs/next_pretraining.md) at 4k and then 8k tokens before
it ends: the data inventory, the schedule, memory and wall-time estimates, the evaluation and go / no-go criteria, the
risks, and the command lines. next6 has since finished (step_317449, val 3.194). Step 0, the tools, is built and
dry-run: see [Step 0: what was built](#step-0-what-was-built-2026-10-26), which also lists what changed from the plan
below (the lr, the W 512 per-head layout, L8's 3,973 steps). The sections after it are the plan as written, with its
numbers corrected where step 0 changed them.

## Step 0: what was built (2026-10-26)

next6 moved its decay before the branch point: `sched.npy` = `[1, 31744, 268435, 6, 126980, 6554, 0, 317449, 0]`
(`decay=0.4`: stable to step 190,469, then linear to 0.1× from step 190,470 to 317,449). So the plan's lrs (made for
`decay=0.2`) are void. `step_293632` is 81.2 % into this decay, at 0.2688× the peak lr.

- **The lr, exact.** A stage is a wsd run whose decay is next6's own decay, which began before the stage's step 1:
  `lr=268435` (next6's peak), `decay_tokens=520110080` (next6's 126,980 decay steps × 4096 tokens), the default
  `lr_min` (6554 in Q16, as next6; `lr_min=0.1` would give 6553), `warmup_tokens=0` (new: no warmup; before it a
  warmup of at least one step at the full peak lr was forced), and `tokens=` such that the decay ends where next6's
  does. In `wsd_factor` the progress of next6's step j is (j − 190469) / 126980.
  - **L4** (4096 × 1, 4096 tokens a step as next6): step s is next6's step 293,632 + s. `tokens=97554432` (next6's
    remaining 23,817 steps), `stop=15872` (= next6's step 309,504). lr **72159 → 41963** (Q32), equal to next6's at
    every one of the 15,872 steps.
  - **L8** (8192 × 1): step s holds next6's steps 309,503 + 2s and 309,504 + 2s and takes the lr of the first (the
    lr at its first token). Its progress (s + 59517) / 63490 is exactly a wsd run of `tokens=32546816` (3,973 steps)
    with the same `decay_tokens=520110080` (63,490 steps of 8192). lr **41959 → 26845** at step 3,973, next6's last
    lr (step 317,449), equal to next6's at every step.
  - Checked with the trainer's own `wsd_factor`: `hybrid_int_train lr SCHED FROM TO` (new mode) on the sched.npy the
    dry runs wrote, `scripts/longctx/check_lr.sh`: 0 of 15,872 and 0 of 3,973 steps differ;
    `tests/test_longctx_schedule.py`.
  - Why `lr=` stays the peak: trit E's η and γ scale with lr_step / lr (`HM.set_etrit`'s lrpeak), as the lr
    multipliers do. The plan's lr=117473 with lr_min=0.4859 would have given the same step lrs (to 0.03 %) but run
    E's trit update at 2.3× next6's strength.
- **L8 is 3,973 steps** (32,546,816 tokens), not 3,972: the 3,973rd ends on next6's last lr exactly. The phase's total
  is 1,300,275,200 tokens, 4096 more than next6's 317,449 steps.
- **The window layout: per head, W 512, sinks 1** (docs/next_pretraining.md "Window size on next6"), measured on the
  branch point itself: `localwindow.py mass runs/next6/step_293632 1024 24` (24 long train documents; heads with
  > 10 % of their mass beyond 512 keys back: 48 of 96, as at step 47616), then `localwindow.py heads MASS head512
  OUT` (new mode): `scripts/longctx/window_heads_next6_W512.npy` (= `runs/longctx/window_heads_next6_W512.npy`), 60
  of 96 heads local with W 512, global heads per layer 8 0 1 1 4 3 3 1 0 7 6 2 (step 47616's: 8 0 1 1 4 2 4 1 0 8 5
  2). The stages give it as `window_heads=FILE sinks=1` (no `window=` / `global=`, which would replace it). It is
  kept in L4's `window.npy`; L8 gives it again.
- **The window sampler**, `examples/long_starts.tern` (tern; `tests/test_long_starts.py`), as §1 item 1 specifies:
  documents found by scanning train.bin (21 s compiled), sources by (length, hash) against `tok/train.<source>.bin`
  (passkey 2,596, mqar 2,396, bookqa 2,886, gutenberg 752 documents), exact counts per kind, shuffled. The recall
  documents are taken in a shuffled order without repeats. The files (`scripts/longctx/make_starts.sh`):
  - `data/next-pile/longctx_l4_starts.npy` (`long_starts DATA 4096 1 15872 61 long=0.55 recall=0.10
    cap=gutenberg:0.25`): 8,730 long windows (2,182 Gutenberg; the books' natural share by windows is 41 %), 1,587
    recall (passkey 567, mqar 479, bookqa 541; 1,587 distinct of the 3,327 documents ≤ 4096 tokens), 5,555 mix;
    5,102 distinct long documents.
  - `data/next-pile/longctx_l8_starts.npy` (`... 8192 1 3973 62 ... cap=gutenberg:0.30 recall_min=4097`): 2,185
    long (656 Gutenberg; natural 59 %), 397 recall (passkey 133, mqar 108, bookqa 156) from the 4,285 documents of
    4097-8192 tokens (the ones L4's recall windows could not use), 1,391 mix.
  - Each with a `.json` summary. Checked against train.bin with numpy: every recall window starts a document of ≤ T
    tokens, every long window lies inside one document. (These next-pile files predate the recall rule below,
    `recall_whole=1`; remade with `recall_whole=0` they are the same bytes.)
- **Recall evaluations at fixed lengths**, `examples/next_synth/recall_tasks.tern` (`tests/test_recall_tasks.py`):
  `data/tasks/next_recall_{passkey,locks,mqar,bookqa}_{1024,2048,4096,8192}.jsonl`, 99 items each (33 per depth 10 /
  50 / 90 %), 88-100 % of L tokens. `NEVER_TRAIN` (bench/tasks.py). docs/modelbench.md "Fixed-length recall". next6's
  end at 1024: passkey 94.9 %, locks 28.3 %, mqar 1.0 %, bookqa 0 %; at 8192 passkey 0 (3 items checked).
- **modelbench** (docs/modelbench.md): `--max-len N` (sequences past the trained window through a decoder of N
  positions with the run's tables, scored at their targets only), `--needle-lens`, `--longctx-docs 1` (windows
  inside one document) and longctx mode `own` (the checkpoint's own tables at every T). The adapter runs on the GPU
  only with `TERN_DEVICE=gpu`: every command here sets it.
- **The go / no-go**, one command per stage: `scripts/longctx/gonogo.sh l4` / `l8` (= `runs/longctx_gonogo.sh`): the
  measurements of §5 on the before / after / control checkpoints (cached per checkpoint in `runs/longctx_eval/`),
  then `examples/longctx_gonogo.tern` prints each criterion with PASS / FAIL and GO / NO-GO (exit 0 / 1; 2 when a
  number is missing; `tests/test_longctx_gonogo.py`). ~1-2 h of GPU per checkpoint (an 8192-token recall item ~3.5
  s, a longctx window at 8192 ~32 s); `QUICK=1` about halves it.
- **The launch scripts** (not started): `scripts/longctx/longctx_4k.sh`, `longctx_8k.sh` (copies in `runs/`), and
  `longctx_after_next6.sh` (waits for next6 to end, checks step_317449 and that no other trainer runs, starts L4).
  Rerunning a stage's script resumes it. `DRY=1` runs 4 steps (`DRY_STEPS=N`) into `runs/longctx-dry-<stage>`;
  `scripts/longctx/dry_run.sh 4k|8k` watches its memory.
- **Dry runs** (2026-10-26, the GPU otherwise idle; the trainer of this branch, `runs/longctx/bin/hybrid_int_train`):

  | stage | steps | footprint (top, peak) | swap | step time | tokens/s | val / vald at the end |
  |---|---:|---:|---|---|---:|---|
  | L4, 4096 × 1, from step_293632 | 30 | 5.5 GB | unchanged (1.3 GB) | 1.67 s over steps 1-10, ~2.15 s over 11-30 (3 AR + 1 diffusion) | ~1,900 | 3.277 / 3.847 (eval_tokens 8192) |
  | L8, 8192 × 1, from step_293632 (no L4 yet) | 12 | 7.7 GB | unchanged (0.9 GB) | 4.3 s over steps 1-10, ~4.0 s over 11-12 | ~1,900-2,000 | 3.197 / 3.680 (16384) |

  So L4 takes ~9.5 h and L8 ~4.5 h, longer than §4's estimate for W 512 (6.4 h + 4.4 h), and the memory is well under
  §3's (≈ 9.9 / 11.7 GB). One 12-step L4 run took 3.9 s per step over its first 10 steps; the 30-step rerun, on the
  same windows (the same losses to the last digit), 1.67 s: expect noise of that size on this machine.

The commands (§7 has the plan's versions; these replace them):

```sh
R=/Volumes/PRO-G40/Code/ternary
scripts/longctx/make_starts.sh            # the binaries (runs/longctx/bin), the starts files, copies into runs/
runs/longctx_dry_run.sh 4k                # optional: 4 steps, memory watched (FROM=... for another checkpoint)
runs/longctx_4k.sh                        # L4 (or: nohup runs/longctx_after_next6.sh &)
runs/longctx_gonogo.sh l4                 # L4's go / no-go, and the table check (eval8192 vs eval8192y)
YARN=8192 runs/longctx_8k.sh              # L8 (YARN=4096 if the table check keeps L4's tables)
runs/longctx_gonogo.sh l8
```

L4's command (`runs/longctx_4k.sh`, TERN_DEVICE=gpu, under `caffeinate -s -i`, appending to `runs/next6-l4.out`):

```sh
runs/longctx/bin/hybrid_int_train train runs/next6-l4 stop=15872 ckpt_every=397 \
    from=runs/next6/step_293632 from_opt=1 head=two groups=runs/next6/groups.npy etrit=1 egamma=0.0005 etau=0.05 \
    efrac=5 elr=0 qlevels=4 data=data/next-pile starts=data/next-pile/longctx_l4_starts.npy seq=4096 batch=1 \
    attn=recompute rope=yarn yarn=4096 yarn_base=1024 window_heads=runs/longctx/window_heads_next6_W512.npy sinks=1 \
    mixed=4 dlen=2048 dblock=16 mask_id=8 \
    sched=wsd tokens=97554432 warmup_tokens=0 decay_tokens=520110080 lr=268435 seed=61
```

L8's (`runs/longctx_8k.sh`, appending to `runs/next6-l8.out`; checkpoints every 99 steps, 2.5 %):

```sh
runs/longctx/bin/hybrid_int_train train runs/next6-l8 ckpt_every=99 \
    from=runs/next6-l4/step_15872 from_opt=1 head=two groups=runs/next6/groups.npy etrit=1 egamma=0.0005 etau=0.05 \
    efrac=5 elr=0 qlevels=4 data=data/next-pile starts=data/next-pile/longctx_l8_starts.npy seq=8192 batch=1 \
    attn=recompute rope=yarn yarn=$YARN yarn_base=1024 window_heads=runs/longctx/window_heads_next6_W512.npy sinks=1 \
    mixed=4 dlen=4096 dblock=16 mask_id=8 \
    sched=wsd tokens=32546816 warmup_tokens=0 decay_tokens=520110080 lr=268435 seed=62
```

(The scripts use absolute paths.) L4 checkpoints every 397 steps (2.5 %: 39 + its end), L8 every 99 (40 + its end):
~1 GB each, ~80 GB for both stages. The control checkpoints are next6's `step_309504` and `step_317449`.

## Summary

- **Data: enough natural long text for both stages, and enough recall data for a 10 % share.** train.bin (what the
  trainer reads) has 450.6M / 298.5M / 185.1M tokens in documents of at least 2048 / 4096 / 8192 tokens. Most of it
  is Gutenberg, FineWeb-Edu, FineMath and Wikipedia. Gutenberg is 27 % of the ≥ 4k tokens and 43 % of the ≥ 8k
  tokens, so its share needs a cap. Recall documents (passkey, mqar, bookqa) that fit a window when it starts at
  the document's start: 3,327 documents (8.7M tokens) under 4096 tokens and 7,612 (34.1M) under 8192.
  - What is missing is tooling, not data: a window sampler (the trainer draws windows uniformly, and at 4k most of
    them would span several short documents), recall evaluations at fixed lengths, and two small modelbench options.
- **Schedule: in the decay, over its last 7.5 % of tokens.** The phase branches from `runs/next6/step_293632`
  (37 × 7936, a checkpoint the run writes anyway). With next6's decay moved to `decay=0.4` it is 81.2 % of the way
  through the decay, at 0.2688× the peak lr (the plan said 62.5 % and 0.438× for `decay=0.2`).
  - **L4**: 65.0M tokens (5.0 % of 1.30B) = 15,872 steps of 4096 × 1.
  - **L8**: 32.5M tokens (2.5 %) = 3,973 steps of 8192 × 1 (step 0: 3,973, not 3,972).
  - The lr continues next6's linear decay per token, exactly (L4: lr 72159 → 41963; L8: 41959 → 26845, the run's
    final lr; step 0).
  - The total stays at 1.300B tokens.
  - next6 itself runs on to its end unchanged and serves as the control.
  - Local / global attention starts at L4: `window=W global=4,9,10,11 sinks=1`, with W a parameter.
  - Block diffusion stays on at `mixed=4`, with `dlen` = T / 2.
- **Memory (footprint, from the code, checked against measured runs):** 4096 × 1 ≈ 10 GB; 8192 × 1 or 4096 × 2 ≈
  11.7 GB (next6 uses 11 GB now); 4096 × 4 or 8192 × 2 ≈ 15.4 GB. 8192 × 3 or more is outside the trainer's bounds
  (B·T ≤ 16384). Stored attention at 4k would add ~9 GB, so every command uses `attn=recompute`.
- **Wall time (W = 1024):** L4 ≈ 7.6 h (2,370 tok/s), L8 ≈ 4.9 h (1,850 tok/s), 12.5 h in all. The same 97.5M tokens
  take 6.6 h at 1k. With full attention it would be 10.0 + 8.4 = 18.4 h. next6 reaches the branch point in ~68 h
  (about 2026-10-24) and its end in ~75 h.

## 1. Data inventory

Measured on `data/next-pile` (read-only, memory-mapped, chunked). A document ends with `<|endoftext|>` (0).
Each train.bin document was matched to its source by (length, sum, sum of squares, first token, last-but-one
token) against the per-source token files `tok/train.<source>.bin`. Every document matched except the 79,506
"injected-error" documents (`docs_with_text_back`: web / code / math text with `wrong <|back|> right` inserted,
which changes their tokens). The `?` row below counts those.

**train.bin** (1.300B tokens, 1,851,342 documents; repeats up to 2× included, as the run sees them), in millions
of tokens in documents of at least L tokens:

| source | ≥ 2048 | ≥ 4096 | ≥ 8192 |
|---|---:|---:|---:|
| fineweb-edu | 115.1 | 69.0 | 38.1 |
| math (FineMath) | 84.1 | 53.4 | 31.1 |
| gutenberg | 79.2 | 79.2 | 79.1 |
| wikipedia | 39.6 | 23.0 | 11.6 |
| python | 38.1 | 16.8 | 6.5 |
| wiki_es / fr / de / pt / it (together) | 22.4 | 11.0 | 4.4 |
| `?` injected-error documents (web, code, math) | 24.9 | 16.9 | 11.8 |
| chat | 9.3 | 0.8 | 0 |
| tern | 2.1 | 1.8 | 1.5 |
| pile, selfcorrect, cosmopedia, europarl, search | 2.2 | 0.0 | 0 |
| **bookqa** (recall) | 12.5 | 10.0 | 0.64 |
| **passkey** (recall) | 11.1 | 8.8 | 0.15 |
| **mqar** (recall) | 9.9 | 7.6 | 0.20 |
| **total** | **450.6** | **298.5** | **185.1** |
| documents | 82,682 | 27,676 | 7,531 |
| as whole non-overlapping windows of L | 386.5 | 254.6 | 163.2 |

The ≥ 4096 column equals `long_docs.npy` (27,676 documents, 298,483,213 tokens). cosmopedia, tinystories, cot,
search, selfcorrect and europarl have essentially no documents above 2k tokens.

**Unique tokens** (the source token files, without repeats, including documents train.bin did not draw): 469M / 306M /
184M at ≥ 2048 / 4096 / 8192. math (repeat 0.715) and python (0.771) were not used in full, so ~25M ≥ 4k math tokens
and ~6M ≥ 4k python tokens were never trained on. A later stage could use them, but they are not in train.bin.

**Recall (synthetic, examples/next_synth/recall.tern on PR #98's branch):** documents of 1k-8k tokens, drawn
uniformly, that ask at the end for something planted earlier. A recall document is useful only if it fits in the
window with its question, so the window has to start at the document's start. In train.bin:

| | documents < 4096 | tokens | documents < 8192 | tokens | documents 4096-8191 (8k only) |
|---|---:|---:|---:|---:|---:|
| passkey | 1,151 | 2.9M | 2,623 | 11.6M | 1,472 |
| mqar | 1,044 | 2.8M | 2,303 | 10.2M | 1,259 |
| bookqa | 1,132 | 3.0M | 2,686 | 12.4M | 1,554 |
| all | 3,327 | 8.7M | 7,612 | 34.1M | 4,285 (25.4M) |

Only 109 recall documents are ≥ 8192 tokens long (their questions do not fit an 8k window).

**Held-out long text** (`data/next-pile/valid_<source>.bin`, the same files as `data/next-pile-vs/<source>/`; documents
≥ 4096 / ≥ 8192): gutenberg 14 books, 1.196M tokens (13 ≥ 8k); wikipedia 88 / 53 (0.96M / 0.75M tokens); math 52 / 15;
fineweb-edu 30 / 11; python 16 / 4; tern 10 / 5; passkey 39 / 0, mqar 42 / 0, bookqa 44 / 2 (69-71 documents each
in all); the mixed valid.bin 52 / 20.

**Is it enough?** At a 10 % share the stages need ~6.5M (L4) and ~3.3M (L8) tokens of recall windows: about 1,590 and
400 windows. That is 0.5 and 0.05 passes over the documents that fit, so the data is enough. Natural long text is
far more than enough: L4 at 55 % long windows reads ~36M tokens from 255M of ≥ 4k windows, and L8 ~18M from 163M of
≥ 8k. What needs building (step 0) is tooling:

1. **The window sampler** (required): `examples/long_starts.tern`, in tern (it reads token files with `tokfile` and
   writes `.npy` with `save_tensor`; no new builtin). It writes the trainer's `starts=FILE`, one int64 window start
   per (step, row). The trainer reads it as `starts[(s − 1) · B + b]`, from step 1 of the new run. Its inputs are
   DATA (train.bin and the per-source token files), T, B, the step count, a seed and the shares. Each window is one
   of three kinds:
   - *long* (55 %): a document ≥ T + 1 tokens, chosen with weight ∝ (length − T) and capped by source (gutenberg
     ≤ 25 % of the long windows at 4k, ≤ 30 % at 8k). The offset is uniform, so the window lies inside the document.
   - *recall* (10 %): a passkey / mqar / bookqa document of length ≤ T, the window starting at its first token. The
     window's tail continues into the next documents of train.bin.
   - *mix* (35 %): a uniform start over train.bin, as the trainer's own windows: short documents packed, so chat,
     code, self-correction and search stay in the phase.

   **The recall rule** (`recall_whole=1`, the default since 2026-10-30): no window starts inside a recall document
   other than at its first token. A window is contiguous, so this is the same as "a window holding any recall
   document's tokens also holds that document's first token": the planted key comes before the question, and a window
   may end part-way into a recall document (its question cut off), never begin part-way into one (its question
   without the key, which teaches guessing a key). Long windows come only from documents that are not recall documents
   (the `_long` recall documents longer than T are left out of the long pool), and a mix start that falls inside a
   recall document is drawn again (the RNG stream continues; the counts per kind stay exact). `recall_whole=0` makes
   the files of before the rule, byte for byte. Measured on data/next-pile2 before the rule: 10,489 of S8's 219,727
   windows started part-way into a recall document (passkey_long 2,994, bookqa_long 2,911, mqar_long 2,684, passkey
   709, bookqa 622, mqar 569; the `_long` ones, 8k-32k tokens, mostly as long windows), 50 of S32's 6,104.

   To find the documents, it scans train.bin once for the 0 tokens (1.3B tokens, in chunks). It finds the recall and
   gutenberg documents by matching (length, a hash of the tokens) against `tok/train.{passkey,mqar,bookqa,gutenberg}.bin`,
   as the counts above were made (exact, no collisions in this pile). It also writes a JSON summary (windows per
   kind and source, distinct documents, the most-repeated document). Its test is a small pytest on a synthetic data
   dir: windows inside their documents, the recall windows at document starts, the shares within sampling error,
   and the same seed giving the same file.
2. **Recall evaluations at fixed lengths and depths** (required for the go / no-go): a `tasks` mode in
   `examples/next_synth/recall.tern` / `main.tern` (PR #98). It writes modelbench "target" items (`{"context": ...,
   "target": " 2890924."}`: greedy exact match and log-likelihood of the answer) for passkey (one key, and 2-5 named
   locks), mqar (first query) and bookqa. There are 100 items per (kind, length) at lengths 2k / 4k / 7.5k and depths
   10 / 50 / 90 %, from the held-out filler `data/next-pile/tmp/filler.valid.txt`. The output goes to
   `data/tasks/next_recall_{2048,4096,7680}.jsonl`. The existing valid documents have random lengths and depths, and only
   ~70 per kind, which is too few to bin.
3. **modelbench**: a `--needle-lens` option (the needle's lengths are hard-coded to 64 / 256 / 1024 / 4096 in
   `tern/std/modelbench.tern`), and a `--max-len` option in `examples/modelbench_hybrid.tern`. Today `max_len` is the
   checkpoint's cfg T, so a 1024-token next6 checkpoint skips the 4096 needle and truncates long task contexts to
   their last 1024 tokens. The training forward is exact at any T ≤ 8192 with the checkpoint's YaRN tables.
4. Optional: a length range for recall.tern's generators (`main.tern passkey OUT BYTES SEED FILLER LO HI`; today
   `target_bytes` is uniform over 1000-8000 tokens). Fresh 2k-4k documents would avoid repeating the 3,327 that fit
   L4, and 8k-16k documents would serve a later 16k stage, which would also need the trainer's T ≤ 8192 bound raised.
   New documents would have to go into a new data dir, for example `data/next-long/`: an APFS clone of next-pile's
   train.bin and train.mask.bin (`cp -c`, no extra space) with the new documents appended by the pile builder
   (`phase0/next_pile.py`, which writes the token files; tern has no raw token-file writer). The valid files would
   be symlinked and meta.json copied (tokfile reads `"dtype": "uint32"` from it).

## 2. Schedule

### When: in the decay, as its last 7.5 %

next6 was planned as `sched=wsd decay=0.2` (sched.npy `[1, 31744, 268435, 6, 63490, 6554, 0, 317449, 0]`) and then
moved to `decay=0.4`: stable to step 190,469, then linear to 0.1× over the last 126,980 steps (sched.npy
`[1, 31744, 268435, 6, 126980, 6554, 0, 317449, 0]`). The numbers below are for the moved decay.

- *Before the decay*: rejected. The long steps would run at the peak lr. The 1k decay that followed would then
  anneal the model on short windows and wash out part of what the long phase taught.
- *During the decay* (**recommended**): branch at `step_293632`, which next6 writes anyway (`ckpt_every=7936`;
  293632 = 37 × 7936). Train 4k and then 8k to the original end, with the decay continued per token. The model is
  annealed on long windows, the total stays 1.30B tokens, and the extra cost is ~6 h. This follows the practice of
  ending pretraining with the long-context data, as MiniCPM puts its long data in the WSD decay and Llama 3 has a
  long-context stage near the end.
- *After the decay* (fallback): `from=runs/next6/step_317449 from_opt=1` at the final lr (26845) for the same 97.5M
  tokens. It is simpler, with no hand-computed schedule, but it adds 7.5 % tokens, and the lr is already at its
  floor for a model annealed at 1k. Use it if the in-decay branch fails for a reason unrelated to its data, for
  example a bad table switch at 8k.

next6 runs unchanged to its end, so it is the control at equal tokens: `step_309504` (= 39 × 7936) against L4's
end, and `step_317449` against L8's.

### The stages

| stage | from | seq × batch | steps | tokens | share of 1.30B | lr (Q32), start → end | rope | mixed |
|---|---|---|---:|---:|---:|---|---|---|
| (next6) | — | 1024 × 4 | 1 → 293,632 | 1,202.7M | 92.5 % | peak 268435, decay from step 190,470 | YaRN 4096 / 1024 | 2, dlen 1024 |
| **L4** | next6/step_293632 | 4096 × 1 | 15,872 | 65.0M | 5.0 % | 72159 → 41963 | YaRN 4096 / 1024 (unchanged) | 4, dlen 2048 |
| **L8** | next6-l4/step_15872 | 8192 × 1 | 3,973 | 32.5M | 2.5 % | 41959 → 26845 | YaRN 8192 / 1024 (see below) | 4, dlen 4096 |

Total 1,300,275,200 tokens, 4096 more than next6's 317,449 steps (1,300,271,104).

- **lr** (superseded by step 0's exact schedule: next6's own decay continued with `warmup_tokens=0`,
  `decay_tokens=520110080`, `lr=268435`). The plan as written: `from=` restarts the schedule over `tokens=`, so each
  stage is its own wsd run with a one-step warmup and a decay over the whole stage from `lr=` to `lr_min=` × lr,
  reproducing next6's lr to within 0.03 %. Its lr= (the stage's first lr, not the peak) would also have scaled trit
  E's update by peak / lr.
  - `from_opt=1` keeps the momentum, the rule states and trit E's update state. A fresh optimizer cost loss in
    every earlier 4k fine-tune (docs/long_context.md "Fine-tuning at 4k": 3.761 → 3.759 against 3.731 with
    `from_opt=1` at the same step).
- **Lengths: 4k first, then 8k.** L4 trains the same YaRN 4096 tables that next6 has trained on since step 1, so
  only the window grows. L8 is short, because its steps cost 2.6× an L4 step per token, and it covers distances
  that only the global layers see.
- **Batch.** 4096 × 1 keeps next6's 4096 tokens per step, so L4's per-step lr slope is next6's. 8192 × 1 is the
  only 8k shape that fits comfortably. 4096 × 2 (~11.7 GB) halves L4's steps at the same tokens and saves no time
  per token. Use it only to reduce gradient noise if L4's train loss is too noisy.
- **YaRN at 8k.** next6's tables are YaRN for 4096 over 1024 (`rope.npy` = [1024, 4096]). They are read back by
  `from=`, so L4 needs no rope option, although the command gives it explicitly. For L8 there are two choices:
  - `rope=yarn yarn=8192 yarn_base=1024`, YaRN's own recipe of one stretch per target length. This changes the
    low-frequency angles and q's temperature, from (0.1 ln 4 + 1)² = 1.30 to (0.1 ln 8 + 1)² = 1.46.
  - Keep the 4096 tables. The 8 local layers never see a distance past W, so only the 4 global layers would
    extrapolate.

  Decide by measuring L4's end both ways at 8k before L8 starts (§4, "table check"): take 8192 tables unless they
  are worse than the 4096 tables on the 4096-8192 buckets by more than the noise (~0.02). On pile5, untrained, the
  4096 tables at 8k broke full attention past 4096 but not the windowed layouts (docs/next_pretraining.md "Local /
  global attention").
- **Local / global.** `window=W global=4,9,10,11 sinks=1` starts at L4, kept in `window.npy` and read by L8's `from=`.
  Untrained, this layout cost +0.0023 nats at 4k and +0.0085 at 8k on pile5 (with W = 1024). W is a parameter: a
  separate measurement is testing 256 / 512.
  - At seq 1024, W = 1024 changes nothing, including under bd3 with dlen 1024, whose positions are t mod 1024. So
    adding it at L4 changes the attention only where the windows bind.
  - If the measurement picks W < 1024, that does change seq-1024 training. Then add `window=W global=4,9,10,11` to
    `runs/next6.extra` at a next6 resume well before step 293,632. A resume's `window=` replaces the kept layout,
    and `window.npy` keeps it from then on. The model then learns the windows at 1k, and the long phase changes
    only the length.
  - The per-head layout (60 of 96 heads local) cost less untrained at 8k (+0.0038), but it is a pile5 measurement on
    another model. Re-measuring it on next6 (`scripts/research/localglobal.py`) is the alternative to the layer
    layout.
- **Block diffusion stays on, at `mixed=4` with `dlen` = T / 2** (2048 in L4, 4096 in L8: one doubled window of T
  rows per step).
  - With next6's `mixed=2 dlen=1024`, half of the phase's steps would be diffusion steps on the first 2 × 1024
    tokens of each window, with no long-range context, so the long phase would be halved.
  - Keeping `dlen=1024` would also leave the diffusion mode untrained on clean prefixes longer than 1k. That
    prefix is exactly what it reads at inference (the AR cache).
  - At dlen = T / 2 the doubled window fits the AR window's buffers (2 dlen = T), so no memory is added. Its
    attention is about half an AR step's: the clean triangle (T²/8 pairs) plus the noisy rows over the clean prefix
    before their block (≈ T²/8), against T²/2 for the causal AR step.
  - The price is that the diffusion objective gets a quarter of the steps instead of half for the last 7.5 % of
    training. Compare `vald` at dlen 1024 against the control (§4).
  - Not tested at this scale: dlen 2048 / 4096 on the d768 model. Run the smoke test in §6 first.

## 3. Memory

From the buffers `HM.ctx`, `gbufs`, `h2_bufs` and `bwd_bufs` allocate (examples/hybrid_int_model.tern) at d768,
12 layers, F 80, 8 heads, the two-level head (243 groups of 729), N = B·T rows:

- **Per row: ~452 KB.**
  - 12 layers × 24.9 KB: X, XM, QKV, the codes, KN, the half copies AH, …
  - ~99 KB outside the layers. The largest parts are the cube's half copy XH (25.6 KB), the dK̂ / dV̂ limbs KH / KL
    of the recomputed attention (24.6 KB), RAW, QH / QT, CT, and the gathered head's 729-wide logits.
  - The backward's 54 KB: DXY 25.6 KB, DQKV, DX / DH / DO, DE.

  That makes 1.85 GB per 4096 rows. Check: the flat 32768-token head adds its N × V int32 logits (131 KB / row),
  which gives 583 KB / row. The measured runs of docs/integer_hybrid.md "Long windows" grew 2.4 GB from 4096 × 1 to
  4096 × 2 (586 KB / row).
- **Attention scratch.** Stored: B·H·T²·(4·NL + 20) bytes (`attn_bytes`), 2.28 GB for next6's 1024 × 4. Recomputed:
  B·H·TC·T·24 bytes, with TC chosen so that B·H·TC·T ≤ 2^25, at most 805 MB at any shape.
- **Fixed part.** The weights, the optimizer and rule states, trit E's states and the head's E copies (EP, EPT, PG:
  ~0.9 GB), Metal and the process: next6's footprint now (11 GB in `top`; RSS 6.9 GB, without the GPU buffers),
  minus its rows in stored mode (4096 × 426 KB = 1.75 GB), its stored attention (2.28 GB) and its diffusion steps'
  recompute scratch (0.24 GB, docs/diffusion.md) ≈ 6.7 GB.
- **Margin: +0.5 GB.** The measured runs had a T-dependent ~0.4-0.7 GB above the per-row model.

| seq × batch | rows N | attention | estimated footprint |
|---|---:|---|---:|
| 1024 × 4 (next6 now) | 4096 | stored | 11 GB (measured) |
| **4096 × 1 (L4)** | 4096 | recompute | **≈ 9.9 GB** |
| 4096 × 2 | 8192 | recompute | ≈ 11.7 GB |
| **8192 × 1 (L8)** | 8192 | recompute | **≈ 11.7 GB** |
| 4096 × 3 | 12288 | recompute | ≈ 13.6 GB |
| 4096 × 4, 8192 × 2 | 16384 | recompute | ≈ 15.4 GB |
| 8192 × 3, 8192 × 4 | > 16384 | — | refused (`ctx`: B·T ≤ 16384) |
| 4096 × 1 | 4096 | stored | ≈ 18 GB (+9.1 GB of T² buffers) |
| 8192 × 1 | 8192 | stored | ≈ 47 GB (+36.5 GB) |

At bd3 with dlen = T / 2 the diffusion context reuses the AR context's buffers (2 dlen = T), so the table holds with
`mixed=4`. On the shared 24 GB Mac (MLX jobs, other agents) the recommended shapes stay at or under next6's
footprint today.

## 4. Wall time

Assumptions, each from a measurement:

- **The rest of the step (GEMMs, head, E, quantizers, rule), G ≈ 600 ms per 4096 rows.** next6 runs at 0.99 s per
  step (steps 39,960 → 44,960 in 4,955 s, 4,130 tokens/s). Of that, the attention at 1024 × 4 is ~370 ms (the
  12-layer profile of docs/gpu_training.md: 373 ms with stored attention). The GEMMs alone are ~360 ms
  ("The GEMMs at the next pretraining's shapes"). G scales with N.
- **Attention per layer** (`hybrid_int_window_bench`, quiet GPU, d768, qlevels=4, `attn=recompute`, batch 1;
  docs/integer_hybrid.md "Grids sized to the windows" and its 8k per-kernel profile):

  | | full (causal) | local, W = 1024 |
  |---|---:|---:|
  | 4096 × 1 | 158 ms | 82 ms |
  | 8192 × 1 | 614 ms | 155 ms |

  - The 4k full number is the 4-layer step of 921 ms minus G at 4 layers (~290 ms), over 4 layers. The 8k numbers
    are the profile's 2455 ms over 4 layers, and 1080 ms for 3 local layers + 1 global layer.
  - These per-layer numbers carry over to 12 layers and the 3^11 head (the attention doesn't depend on either).
  - For another W, a local layer costs the full layer × (2TW − W²) / T² (the causal pairs within the window) × ~1.15
    (the measured overhead at W = 1024).
- **A diffusion step costs G + 0.5 × the AR step's attention** at dlen = T / 2 (§2). This is not measured.
- **The GPU is as next6 sees it now** (other agents' light jobs). A second large GPU job would make everything 1.2-2×
  slower, and checkpoints with their val add ~1-2 min each.

Step = G + 4 global layers + 8 local layers. With `mixed=4`, 3 AR steps and 1 diffusion step:

| stage | layout | AR step | diffusion step | mean step | tokens/s | time |
|---|---|---:|---:|---:|---:|---:|
| L4, 15,872 × 4096 | W = 1024, 8 local + 4 global | 1.89 s | 1.24 s | 1.73 s | 2,370 | **7.6 h** |
| | W = 512 (estimate) | 1.57 s | 1.09 s | 1.45 s | 2,820 | 6.4 h |
| | W = 256 (estimate) | 1.41 s | 1.00 s | 1.31 s | 3,140 | 5.8 h |
| | full attention | 2.50 s | 1.55 s | 2.26 s | 1,810 | 10.0 h |
| L8, 3,972 × 8192 | W = 1024 | 4.90 s | 3.05 s | 4.43 s | 1,850 | **4.9 h** |
| | W = 512 (estimate) | 4.34 s | 2.77 s | 3.95 s | 2,080 | 4.4 h |
| | W = 256 (estimate) | 4.00 s | 2.60 s | 3.65 s | 2,240 | 4.0 h |
| | full attention | 8.57 s | 4.88 s | 7.65 s | 1,070 | 8.4 h |

- With W = 1024 the phase is 12.5 h, against 6.6 h for the same tokens at 1k (+6 h), or 18.4 h with full attention.
- At 8k the 4 global layers are 2.5 of the 4.9 s, so a smaller W gains little there. A smaller W helps L4 more.
- Evaluation (§5) adds ~1-2 h of GPU per checkpoint set.
- The control: next6 finishing past the branch point costs its 23,817 steps (6.6 h), which it runs anyway. So the
  phase adds 12.5 h after next6 ends, about 2026-10-24/25.

## 5. Evaluation and go / no-go

**Checkpoints compared** (all exist or will, at equal tokens):

| | before | after | control at equal tokens |
|---|---|---|---|
| L4 | `runs/next6/step_293632` (the branch point) | `runs/next6-l4/step_15872` | `runs/next6/step_309504` |
| L8 | `runs/next6-l4/step_15872` | `runs/next6-l8/step_03972` | `runs/next6/step_317449` (next6's end) |

**What to measure** (the commands are in §7):

1. **Short context**, which must not regress. Measure the trainer's `eval` at seq 1024 × 4 on valid.bin and on each
   source's valid file (`valid=`, 262,144 tokens each, or the whole file when smaller). Measure `vald`, the diffusion
   bound at next6's own dlen 1024, so the runs compare. Run modelbench's multiple-choice tasks and the chat checks.
2. **Loss by position**: modelbench `longctx` (decoder, exact) with the buckets [0, 256) … [6144, 8192) on
   `valid_gutenberg.bin`, plus `valid_wikipedia.bin` and `valid_math.bin` (8 windows each). Also the trainer's mean
   `eval` at seq 4096 and 8192 per source.
   - Caveat: longctx's `yarn` mode uses YaRN for each target T over 1024. For a run trained with other tables it is
     not the model's own tables (next6 and L4 at 8192; L8 at 2048 / 4096). The trainer's `eval` always uses the
     checkpoint's `rope.npy` unless `rope=` / `yarn=` override it.
   - So report longctx at T = 8192 (all buckets) for every model, which is the "8192 tables" view, and the trainer's
     eval for the "own tables" view.
3. **Retrieval:**
   - modelbench `needle` at 1024 / 4096 / 8192, which needs `--needle-lens` and `--max-len` (step 0.3); the 1k
     checkpoints are scored at 4k / 8k with their own tables.
   - The recall tasks of step 0.2: passkey / mqar / bookqa exact match and answer log-likelihood by length 2k / 4k /
     7.5k and depth.
   - The per-source valid losses of passkey / mqar / bookqa (item 1) are dominated by filler text, so they are
     reported but not used for the decision.
4. **Table check before L8**: L4's end evaluated at 8192 with its own 4096 tables (trainer `eval seq=8192`) and with
   8192 tables (`rope=yarn yarn=8192 yarn_base=1024`), on gutenberg and wikipedia. This picks L8's rope (§2).

**Go / no-go for adopting L8's end as the next base model** (against the control `runs/next6/step_317449`; paired
modelbench comparisons with `examples/modelbench_compare.tern`):

- **Short context, no regression.**
  - val (seq 1024) within +0.010 nats of the control.
  - No source's seq-1024 valid loss worse by more than 0.03.
  - At most one multiple-choice task worse at |z| ≥ 2.
  - `vald` (dlen 1024) within +0.05.
  - The chat checks no worse.
- **Long context is used.**
  - longctx at 4096 and 8192 (gutenberg) with `delta` ≤ 0: the last bucket no worse than [0, 1024).
  - The 6144-8192 bucket ≥ 0.05 nats below the control's at 8192 (the control in its better rope mode).
- **Retrieval appears.**
  - needle `effective_len` ≥ 4096 (the control is expected at ≤ 1024, its training window).
  - Passkey exact match ≥ 0.8 at 4k and ≥ 0.5 at 7.5k.
  - mqar ≥ 0.3 at 4k.

  The base models so far retrieve nothing past their window (docs/long_context.md "Retrieval": passkey 0.00 at every
  length), so these thresholds measure a skill the phase has to create.

L4 alone is judged against `step_309504` with the same rules at 4k. If L4 fails the short-context rule, don't start
L8: fix L4 first (below). If L8 fails only its 8k rules while L4 passed, L4's end is the base (decayed to 0.21× peak
only). In that case, use a short L4-length decay or the fallback.

**No-go** keeps the control as the base. What to change depends on what failed:

- The short-context rule only: raise the *mix* share (35 → 50 %) or shorten the phase.
- The long rules: raise the *recall* share (10 → 20 %), check the sampler's summary (windows really inside long
  documents), or use the after-decay fallback with fresh tables.

**Early stop during L4.** Compare the 4k val of the checkpoints at steps 1985 and 3970 (L4 checkpoints every 397
steps) with the branch point's eval at 4k (`runs/longctx_gonogo.sh l4 runs/next6-l4/step_01985` measures one). If the 4k val rises by more than 0.05, stop and check the optimizer state (`from_opt=1` given, `E.tacc`
loaded).

Note: `runs/bench-next6-39680-quick.out` ran modelbench with the adapter's default `--data data/mix/valid.bin`. That
is the 32k-token corpus (uint16 ids), read as 3^11 ids, so its `lm.*` and `needle.*` numbers (lm.nll 4.36; needle accuracy
0.17 / 0.08 / 0 at 64 / 256 / 1024) are not valid for next6. Every next6 benchmark has to pass `--data data/next-pile/valid.bin` (and
`--longctx-data data/next-pile/valid_gutenberg.bin`). `bench.run` has no option to pass `--data` through, so §7 calls
the adapter directly. Synthetic induction / recall and the text tasks are unaffected.

## 6. Risks, and how the run resumes into the phase

**The phase cannot be a resume of runs/next6.** A resume (`RUN/resume.npy` found) takes the batch shape from
`RUN/cfg.npy`, and `seq=` / `batch=` on a resume are ignored without a message. `branch=` keeps the parent's cfg as
well. Only `from=STATE` sets them (`hybrid_int_train.tern`, the cfg setup of `train`). So each stage is a new run dir
started with `from=... from_opt=1`, and runs/next6 is only read.

What changes on that `from=` and what has to be given, by the PR #112 audit (docs/integer_hybrid.md; next6's
checkpoints have no `E.tset.txt`, which postdates them):

| option | next6 | L4 / L8 | kept by the trainer? | if left out |
|---|---|---|---|---|
| `seq=` `batch=` | 1024, 4 | 4096 × 1 / 8192 × 1 | cfg.npy; set only by `from=` | the parent's 1024 × 4 |
| `attn=recompute` | stored | recompute | **no** (same integers) | stored T² buffers: +9 GB at 4k, +36.5 GB at 8k (OOM) |
| `rope=yarn yarn= yarn_base=` | 4096 / 1024 | 4096 / 1024, then 8192 / 1024 | rope.npy (read by `from=`) | L4: the parent's tables (fine); L8: L4's |
| `window= global= sinks=` | none | W, 4,9,10,11, 1 | window.npy (read by `from=`) | L4: full attention; L8: L4's layout |
| `mixed= dlen= dblock= mask_id= dcap= dattn=` | 2, 1024, 16, **8** | 4, T / 2, 16, **8** | **no** | no diffusion; `mask_id` 7 instead of 8 trains another MASK row |
| `etrit=1` | 1 | 1 | **no** (warns) | E switches to srm |
| `egamma etau efrac elr` | defaults | the same, given explicitly | E.tset.txt (not in next6's checkpoints) | the defaults, which are next6's |
| `data=` `starts=` | next-pile, none | next-pile, the sampler's file | **no** | uniform windows: at 4k mostly packed short documents, so no long-context training, and nothing says so |
| `head=two` (groups) | two | from the checkpoint | groups.npy | the same map |
| `qlevels=4` | 4 | 4 | qlevels.npy (read by `from=`) | the same |
| schedule (`tokens lr lr_min warmup_tokens decay_tokens`) | wsd | new per stage | the new run's sched.npy | warmup from 0 over 10 %, cosine or no decay |
| `seed=` | 6 | 61 / 62 | sched.npy | 0. With 6, the new run's step counters restart at 1, so the rounding and masking streams would repeat next6's first steps |
| `from_opt=1` | — | 1 (first session only) | — | a fresh optimizer (a loss bump, new trit-E state) |
| `ckpt_every=` | 7936 | 397 / 99 (2.5 %) | no (harmless) | every 10 % |
| `stop=` | — | 15872 / none | no (L4's `tokens=` runs to next6's end: `stop=` ends the stage) | L4 runs on to 23,817 steps |

Within a stage, a stopped L4 or L8 resumes by rerunning the *same* command. With `resume.npy` present, `from=`,
`from_opt=`, the schedule options, `seq=` and `batch=` are then ignored or match. The unkept rows (`attn=`, the
`mixed=` group, `etrit=1`, `data=`, `starts=`) are on the command line again. Keep each stage's command in one
script (§7) and rerun that script, never a hand-typed variant.

**Other risks:**

- **dlen 2048 / 4096 at d768 is untested** (the tests cover dlen ≤ 1024 at this scale). Before L4, run a 20-step smoke
  run from the branch point with L4's options (`stop=20 ckpt_every=10 eval_tokens=8192`, `TERN_GC_STATS=1`). It
  checks the memory (≤ 11 GB footprint), the step time (§4 within ~30 %), and that the train / dtrain lines and the
  checkpoint look normal. Then delete the smoke run dir. Do the same at 8k from any L4 checkpoint before L8.
- **The trainer binary.** next6 runs `.claude/worktrees/pretest/build/hybrid_int_train`, built before the windows
  (#111, #115). Build the phase's trainer from main in its own worktree (§7), and never overwrite pretest's binary
  while next6 runs.
- **Gutenberg drift.** Books are 43 % of the ≥ 8k text. The sampler's cap (≤ 25-30 % of long windows) and the 35 %
  mix share are the guard. Watch the per-source valid losses: books improving while web / code get worse is the
  sign.
- **The YaRN switch at L8** is a function change at every position, as is any table change. The table check (§5)
  decides it. If the 8192 tables cost more than they gain, keep the 4096 ones: only the global layers see > 4096.
- **Untrained windows at L4** (+0.002-0.009 nats untrained at 4k-8k on pile5). They train in during L4. A W < 1024
  should start at 1k instead (§2).
- **Repeats.** At the planned shares, recall documents that fit 4k get ~0.5 passes and the most-used long documents
  ~1-2 passes, on top of their ~1 pass in next6. That is acceptable. Larger shares should use fresh recall documents
  (step 0.4).
- **Recall windows** must start at a document's start: a document longer than T has its question cut off, and a
  window that ends at the document's end can miss the key. The sampler only uses documents of length ≤ T.
- **Disk.** Checkpoints are ~1 GB each (next6 writes 40 at its 7936 interval). `runs/next6/step_293632`,
  `step_309504` and `step_317449` have to be kept until the comparison is done.
- **The shared machine.** Run the phase as the only GPU job. Hold merge checks during it, as for next6.

## 7. Commands

The plan's commands, kept for the record; **step 0's commands replace them** (its schedule, layout, L8 length and
file names differ).

```sh
R=/Volumes/PRO-G40/Code/ternary
W=$R/.claude/worktrees/longctx                 # a worktree at main (with step 0 merged); git worktree add ...
P=$R/data/next-pile
WIN=1024                                       # local window W (the window-size measurement may pick 256 / 512)
cd $W
uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
uv run python -m tern.compiler examples/modelbench_hybrid.tern -o build/modelbench_hybrid
uv run python -m tern.compiler examples/long_starts.tern -o build/long_starts            # step 0.1
B=$W/build/hybrid_int_train

# step 0.1: the windows (CPU, a minute; read-only on the pile; files in runs/)
./build/long_starts $P 4096 1 15872 61 long=0.55 recall=0.10 mix=0.35 cap=gutenberg:0.25 out=$R/runs/next6-l4.starts.npy
./build/long_starts $P 8192 1 3972 62 long=0.55 recall=0.10 mix=0.35 cap=gutenberg:0.30 out=$R/runs/next6-l8.starts.npy
# step 0.2: recall tasks at fixed lengths / depths (CPU), PR #98's generator with the new tasks mode
uv run python -m tern.compiler examples/next_synth/main.tern -o build/next_synth
for L in 2048 4096 7680; do
  ./build/next_synth tasks $R/data/tasks/next_recall_$L.jsonl $L 7 $P/tmp/filler.valid.txt $R/data/mix/text/gutenberg.valid.txt
done
```

The smoke runs and the stages. The scripts are zsh, like runs/next6.sh, for `${=L4}`. L4 and L8 each go in their
own script (`runs/next6-l4.sh`, `runs/next6-l8.sh`), and a stop is resumed by rerunning it:

```sh
# L4: 4096 x 1, from next6's step 293632 (62.5 % into its decay), the decay continued per token
L4="from=$R/runs/next6/step_293632 from_opt=1 head=two etrit=1 egamma=0.0005 etau=0.05 efrac=5 elr=0 qlevels=4 \
    data=$P starts=$R/runs/next6-l4.starts.npy seq=4096 batch=1 attn=recompute \
    rope=yarn yarn=4096 yarn_base=1024 window=$WIN global=4,9,10,11 sinks=1 \
    mixed=4 dlen=2048 dblock=16 mask_id=8 \
    sched=wsd tokens=65011712 warmup_tokens=4096 decay_tokens=65011712 lr=117473 lr_min=0.4859 seed=61"
TERN_GC_STATS=1 $B train $R/runs/next6-l4-smoke ${=L4} stop=20 ckpt_every=10 eval_tokens=8192   # then rm -r it
caffeinate -s -i $B train $R/runs/next6-l4 ${=L4} ckpt_every=1984 >> $R/runs/next6-l4.out 2>&1

# table check (section 5), then L8: 8192 x 1 from L4's end; YARN=8192 unless the check says 4096
YARN=8192
L8="from=$R/runs/next6-l4/step_15872 from_opt=1 head=two etrit=1 egamma=0.0005 etau=0.05 efrac=5 elr=0 qlevels=4 \
    data=$P starts=$R/runs/next6-l8.starts.npy seq=8192 batch=1 attn=recompute \
    rope=yarn yarn=$YARN yarn_base=1024 \
    mixed=4 dlen=4096 dblock=16 mask_id=8 \
    sched=wsd tokens=32538624 warmup_tokens=8192 decay_tokens=32538624 lr=57073 lr_min=0.4704 seed=62"
TERN_GC_STATS=1 $B train $R/runs/next6-l8-smoke ${=L8} stop=10 ckpt_every=5 eval_tokens=16384   # then rm -r it
caffeinate -s -i $B train $R/runs/next6-l8 ${=L8} ckpt_every=993 >> $R/runs/next6-l8.out 2>&1
```

(L8 takes the window layout from L4's `window.npy`. The decay checkpoints of the control are next6's own.)

Evaluation, for each checkpoint S of §5 (GPU, one job at a time):

```sh
V=$P/valid.bin,$P/valid_gutenberg.bin,$P/valid_wikipedia.bin,$P/valid_math.bin,$P/valid_fineweb-edu.bin,\
$P/valid_python.bin,$P/valid_chat.bin,$P/valid_passkey.bin,$P/valid_mqar.bin,$P/valid_bookqa.bin
$B eval $S data=$P seq=1024 batch=4 eval_tokens=262144 valid=$V                                 # short context
$B eval $S data=$P seq=1024 batch=4 mixed=1 dlen=1024 dblock=16 mask_id=8 seed=6                # vald at next6's dlen
$B eval $S data=$P seq=4096 batch=1 attn=recompute eval_tokens=262144 valid=$V                  # 4k, own tables
$B eval $S data=$P seq=8192 batch=1 attn=recompute eval_tokens=262144 valid=$V                  # 8k, own tables
$B eval $S data=$P seq=8192 batch=1 attn=recompute eval_tokens=262144 valid=$V rope=yarn yarn=8192 yarn_base=1024
for D in gutenberg wikipedia math; do
  TERN_DEVICE=gpu TERN_LINE_BUFFERED=1 ./build/modelbench_hybrid $S --only longctx --data $P/valid.bin \
    --longctx-data $P/valid_$D.bin --longctx-lens 4096,8192 --longctx-seqs 8 --longctx-modes yarn \
    --name "$(basename $(dirname $S))/$(basename $S) longctx $D" --out $R/runs/bench_long.jsonl
done
TERN_DEVICE=gpu TERN_LINE_BUFFERED=1 ./build/modelbench_hybrid $S --only lm,induction,recall,needle,tasks,consistency \
  --data $P/valid.bin --max-len 8192 --needle-lens 1024,4096,8192 \
  --tasks $(ls $R/data/tasks/*.jsonl | paste -sd, -) \
  --name "$(basename $(dirname $S))/$(basename $S)" --out $R/runs/bench_long.jsonl
uv run python -m bench.chat_checks $S --device gpu --json $R/runs/chat_$(basename $(dirname $S))_$(basename $S).json
uv run python -m tern examples/modelbench_compare.tern $R/runs/bench_long.jsonl --base 0          # paired differences
```

The trainer's `eval` on the 1k checkpoints (`step_293632`, `step_309504`, `step_317449`) at seq 4096 uses their YaRN
4096 tables. At 8192 it uses the same tables, or the 8192 ones on the last line. The comparison is then the same as
for the phase's checkpoints.
