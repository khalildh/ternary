# Unified training: one likelihood loss over static data and RL samples

Song, Zhang, Tajwar et al., "Training Foundation Models with a Single Algorithm" (arXiv 2610.40564, CMU, 2026) put
pretraining, midtraining, SFT and RL under one maximum-likelihood objective. Training then becomes a choice of which
data to train on, in what proportions, and when. Staged training is the special case where all the weight sits on
one source at a time. This page covers how that maps onto the integer trainer, what is built, a CPU pilot, and the
plan for the Mac.

## The idea, and why it suits the integer trainer

For a binary reward, the MaxRL gradient (Tajwar et al. 2026) is the likelihood gradient of the policy's
**success-conditioned** distribution π⁺(y | x) = π(y | x, r = 1). One update is maximum likelihood on the correct
samples. With N samples per prompt, k of them correct, each correct sample gets weight 1/k, and a prompt with k = 0
gets nothing. Every source then shares one loss, a weighted token cross-entropy:

| source | prompt tokens | completion tokens |
|---|---|---|
| pretraining, midtraining | 1 (no prompt) | 1 |
| SFT | 0 | 1 |
| RL (MaxRL) | 0 | 1/k on correct samples, 0 on wrong ones |

Mixing sources means choosing each one's token share. The paper's results at 124M parameters (close to our d768 L12)
come from a fixed 20B-token pretraining corpus, a 510M-token midtraining corpus of oracle solutions to reasoning
puzzles, and RL on larger instances of the same puzzles:

- Mixing midtraining data into late pretraining and into RL beat staged training on pass@1, on pass@16 and on puzzles
  larger than any seen in training.
- Held-out pretraining loss stayed at the pretrain-only level (2.54 nats, against 4.1 for the best staged run).
- The mixed models were better starting points for later RL on a new task.
- One shared loss beat separately normalized losses joined by a tuned coefficient.

**Why it fits here.** The integer trainer already takes per-token loss masks (`train.mask.bin`, the SFT path) and
normalizes the sum loss by the full B·T tokens, so a source's weight is its token share, as in the paper. It needs no
negative weights, unlike the bAbI GRPO (`examples/grpo.tern`, float hybrid), where wrong replies get −A. Exact 1/k
weights are not needed either. **Keeping one correct sample per solved prompt, chosen uniformly, with weight 1 has the
MaxRL gradient as its expected value**, since the uniform choice's mean is the average over the correct samples. RL
therefore becomes rejection sampling written out as an ordinary masked data dir. The trainer and the trit update run
unchanged, and keeping *every* correct sample at weight 1 gives the binary REINFORCE target (the paper's Table 2: the
same π⁺, prompts weighted by their pass rate).

Generation and training need not be synchronous. Samples from an older checkpoint ν fit ν's success-conditioned
distribution ν⁺ (the paper's §3.2, "arbitrary generators"), which is still a likelihood objective. So rounds of
"sample with checkpoint t, train k steps on the mixture" are sound, and on one shared Mac they are simpler than the
paper's asynchronous generator.

## What is built

| part | where |
|---|---|
| data sources with share schedules | `examples/hybrid_int_train.tern` `sources=` |
| rejection sampling into a masked data dir | `examples/hybrid_int_gen.tern` `tasks=` |
| task files, the strict check, keep=one / all, data dir writing | `examples/maxrl.tern` |
| puzzles with step-by-step oracle solutions | `examples/puzzles.tern` |
| tests | `tests/test_unified_training.py` |
| CPU pilot | `scripts/research_unified/pilot.sh` |

### `sources=`: mixing data dirs

```sh
hybrid_int_train train RUN sources=data/mix:1,data/puzzles:0.02~0~0,runs/rl3:0.05 data=data/mix val_sources=1 ...
```

- **One source per window.** Each window of a step comes from one source, drawn by the data PRNG in proportion to the
  sources' shares at that step. Its start within that source's `train.bin` is then drawn as before, and it takes that
  source's loss mask (every target counts when the source has none).
- **Shares are schedules.** A share is a constant, or knots `A~B~C...` spread evenly over the span with linear
  interpolation between them. `0.01~0` is a linear decay, `0~0.01` a linear growth, and `0.02~0~0` a decay to 0 by
  halfway. These cover the paper's four schedules (constant, full annealing, linear growth, half annealing). Shares
  are relative weights, normalized at every step, in Q16 integers, so every machine draws the same windows.
- **The span** is the session's steps (step0 + 1 .. steps) when `sources=` is first given. Branch the decay with
  `branch=` to schedule a mixture over the decay. `RUN/sources.txt` keeps the span and the shares, and a resume reads
  them back: a run stopped and resumed ends with the same checkpoint bytes (tested). `sources=` on a resume replaces
  the shares; `sources_span=A:B` sets the span.
- **Logging.** `data=` still names the val data (default: the first source). `val_sources=1` also logs each source's
  own `valid.bin` loss at every val (`valsrc STEP K LOSS`), which measures retention / forgetting per source. The log
  also counts the windows trained per source (`sources STEP n0 n1 ...`).
- **Data constraints.** `sources=` excludes the single-corpus `starts=` file and image data. Use the explicit routing
  options below for block diffusion and certified per-source starts. A `branch=` from a `step_NNNNN` state replays the
  parent's PRNG as a single-source run. Legacy sources runs can branch from their `resume_NNNNN` state.
- **Plain runs are unchanged.** Without `sources=` the trainer draws exactly as before (checkpoints compared byte for
  byte).

### Explicit objectives and certified starts

For a one-row continuation, `source_objectives=mixed,ar` assigns each source an
objective in `sources=` order. `mixed=4` keeps the global fourth-step cadence.
A step enters diffusion only when the selected source is marked `mixed` and
its global step is divisible by four. A selected `ar` source always uses causal
next-token loss, including on a scheduled diffusion step. Keep native skill and
tool trajectories on `ar` so later tool results cannot enter their prediction
context through a diffusion block. The selected source supplies the loss mask.
AR uses next-token positions and diffusion uses unshifted token eligibility.
`vald` reads validation from a `mixed` source, preferring `data=` when eligible.

`source_starts=1` reads `train.starts.npy` from every source directory. The file
contains a nonempty little-endian `int64[W]` pool of starts whose `T+1` tokens
fit in that source. The data producer certifies document and trajectory
boundaries. The trainer checks array bytes and token bounds. Each row consumes
the usual two Park–Miller draws. The first selects a source and the second
selects a start modulo that source's pool length. A source with exactly one
complete `T+1` window can provide `[0]`.

A routed run saves its source order and share span, objectives, input window,
seed, diffusion settings and raw start-pool hashes in `RUN/source_routing.txt`.
Same-run resume restores the data PRNG from `state.npy` and checks the saved
routing profile. Repeat the same seed and diffusion options when resuming.
`from=STEP from_opt=1` starts a new data PRNG session while carrying the model
optimizer. The `route` lines in `log.txt` give the selected source IDs and
starts, objective and counted targets for each completed update.

For the `next6-l8` profile at `step_03973`, use `batch=1 seq=8192 mixed=4
 dlen=4096 dblock=16 mask_id=8`. Keep the model's original optimizer settings
when making the continuation. The focused source-routing fixtures exercise the
actual selection and mask helpers with small arrays and no model execution.

### `tasks=`: rejection sampling

```sh
hybrid_int_gen RUN/step_N tasks=tasks.tsv out=runs/rl1 rows=8 n=256 temp=1.0 topk=0 keep=one valid=50 samples=5
```

- **Sampling.** For each task, `rows=` samples are decoded together from its prompt (`<|endoftext|>`, then the prompt
  in the run's tokenizer). Each task's seed is `seed + its index`, so a run reproduces.
- **The check** (`maxrl.check`) is strict: the reply ended at a stop id, and once lowercased with whitespace collapsed
  it ends with "so the answer is ANSWER." (the bAbI RL's `check_strict`).
- **What is kept.** `keep=one` (MaxRL) keeps one correct sample per solved task; `keep=all` (REINFORCE) keeps every
  correct one.
- **The data dir.** Kept samples are written as documents `[<|endoftext|>, prompt, reply, <|endoftext|>]`, with mask 1
  on the reply and its closing `<|endoftext|>`, into `train.bin` + `train.mask.bin`. `valid=K` puts the last K tasks'
  documents in `valid.bin` instead.
- **Stats.** `stats.tsv` has one row per task; `summary.txt` gives pass@1 and pass@rows, overall and per family and
  size. `eval=1` writes only the stats, which makes the same command the evaluation.

Task files (`maxrl.task_line` / `parse_task`): one task per line, `prompt TAB answer [TAB family TAB size]`, with
`\n`, `\t` and `\\` escaped.

### `puzzles`: oracle solutions with a difficulty knob

`examples/puzzles.tern` has three families, each with a size:

| family | the puzzle at size s |
|---|---|
| `add` | two s-digit numbers, added column by column with carries |
| `chain` | a start number and s operations (+ k, − k, × k) |
| `track` | people moving between rooms (s moves), then where one of them is |

Each document reads `Question: Q\nAnswer: STEPS So the answer is A.`, and a task's prompt ends at `Answer:`.

- `puzzles traces DIR tokenizer=...` writes the midtraining corpus as a data dir: whole documents, every token trained.
- `puzzles tasks FILE lo= hi=` writes task files; sizes above the traces' `hi` test generalization.

As in the paper, the traces demonstrate the operations at small sizes, RL extends them to larger ones, and
evaluation goes larger still.

## Pilot (CPU, tiny model)

`scripts/research_unified/pilot.sh`, run in a Linux container on the CPU:

- **The base model.** A d128 L2 integer hybrid with a 400-token BPE trained on the puzzle text, trained on 1M tokens
  of traces at sizes 1..3. It reaches val loss 0.515.
- **The rounds.** Three rounds per arm. Each round samples 200 new tasks at sizes 1..4 (rows=8, temp 1, keep=one)
  with the current checkpoint, then trains 100 steps of 8 × 128 tokens from it (wsd, constant lr 1e-3, a fresh
  optimizer each round).
- **The arms.** *Staged* trains on the samples alone; *unified* mixes them 1:1 with the traces.
- **Evaluation**, after every round: pass@1 and pass@8 on 100 held-out tasks at sizes 1..3 (base) and 100 at sizes
  4..5 (extended), and the traces' val loss (retention).

pass@1 / pass@8 on 100 held-out tasks each (temperature 1, 8 samples), and the traces' val loss (nats):

| round | staged base | staged ext | staged traces loss | unified base | unified ext | unified traces loss |
|---:|---|---|---:|---|---|---:|
| 0 (base model) | 0.113 / 0.38 | 0.035 / 0.22 | 0.515 | 0.113 / 0.38 | 0.035 / 0.22 | 0.515 |
| 1 | 0.076 / 0.33 | 0.041 / 0.18 | 0.740 | 0.076 / 0.37 | 0.030 / 0.17 | 0.547 |
| 2 | 0.064 / 0.27 | 0.036 / 0.16 | 1.067 | 0.118 / 0.39 | 0.031 / 0.18 | 0.540 |
| 3 | 0.061 / 0.18 | 0.030 / 0.16 | 1.388 | 0.114 / 0.35 | 0.035 / 0.18 | 0.539 |

What the pilot shows, and what it doesn't:

- **Retention.** Staged training forgets the demonstrations, and this drags the RL itself down. The traces' loss climbs
  0.52 → 1.39, base pass@8 falls 0.38 → 0.18, and the fraction of tasks the sampler solves falls with it (sampled
  pass@1 0.104 → 0.069 → 0.068). Unified training keeps the traces' loss within 0.03 of the base model, and base
  pass@1 / pass@8 where they started. This is the paper's retention result (its Figure 6) in miniature.
- **No RL gain, in either arm.** Extended tasks (sizes 4..5) do not improve, and the staged run gets worse. The
  pilot is far too small for that: a 2-layer d128 model, 60-80 kept samples (3.4-4.5k tokens) per round, and 100
  steps × 1k tokens on them. Staged training repeats each round's samples about 22 times, unified about 11. The
  paper's runs use thousands of updates on fresh samples. The pilot exercises the pipeline and shows the retention
  effect; it says nothing about whether RL helps at this scale. The next step is fresh samples per step (many more
  tasks per round, or fewer steps), on the Mac.
- **Noise.** One seed per arm, and 100 tasks per eval: a standard error of about 0.01 on pass@1 and 0.04-0.05 on
  pass@8.

## Plan on the Mac

1. **Traces in the real tokenizer.** `puzzles traces data/puzzles tokenizer=data/mix/tokenizer.json n=...` (about 60
   tokens per document: 1M documents ≈ 60M tokens), plus task files at sizes 1..4 (RL) and 5..6 (generalization).
2. **Midtraining in the decay** of a small run (d384, mix corpus): `branch=` the decay with
   `sources=data/mix:1,data/puzzles:S`. Compare S = 0 (staged: puzzles afterwards), constant S, and `S~0~0` (half
   annealing); the paper's useful range was 0.5-5 %.
3. **RL rounds** on each branch, as the pilot does, with the mix and the traces kept in the mixture (unified), against
   samples only (staged).
4. **Compare at equal total compute**, counting the generation tokens (the decoder at d768 runs about 2.5k tokens/s
   batched, against 4k tokens/s for training). Measures: pass@1 and pass@8 base / extended / generalization,
   `valsrc` on the mix (retention), modelbench.
5. **Then next6-scale**, if the d384 result holds: a few percent of the decay, not the paper's 95 % RL share in its
   final phase.

## Open questions, and what is left out

- **Right answer, wrong steps.** An outcome-only reward keeps replies whose steps are wrong ("15 − 3 = 9. 4 − 7 = 6.
  So the answer is 6."). The puzzles have oracle steps, so a step check (the bAbI RL's `step=λ`) is cheap to add.
  Whether to keep such samples is an experiment of its own.
- **Exact 1/k weights and continuous rewards** (TailRL) need weights in the masks (a byte per token as a Q-weight
  instead of 0/1). The block-diffusion steps already weight dlogits per row, so the trainer has the machinery.
  keep=one is unbiased, but noisier when k is large.
- **Batching.** One task at a time is decoded with its rows together. Batching prompts of different lengths would
  speed up sampling, which is the dominant cost.
- **No asynchronous generator.** Rounds only, as in the pilot.
