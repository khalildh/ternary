# Phase 3: the equal-memory experiment

The hypothesis from `ternary_project_brief.md`: at a fixed memory budget, latent-free ternary
training (`lf-fused`: int8 trits, a 2-trit accumulator, the trit update fused into the backward
pass) beats float AdamW and BitNet-style ternary training. It does not win because it is better
per parameter. It wins because it fits a bigger model into the same memory and trains it for
the same wall-clock time.

This document fixes the design, the fairness rules and the verdict rule **before any data
exists**. Everything except the "Results" section was written, and the verdict code was
committed, before the first real run.

Status (2026-10-09): one run was done, at the **0.5 GB budget only**, with **one seed per
method**, at the user's request. The pre-registered 3-seed rule therefore cannot be applied,
and the result is a single-seed reading; see Results. The 2 GB and 1 GB budgets and the
remaining seeds have not been run.

Code:

- `phase2/equal_memory.py`: one run.
- `phase2/run_equal_memory.py`: the sequence of runs, the load gate and the size check.
- `phase2/analyze_equal_memory.py`: the tables and the verdict.
- `tests/test_equal_memory.py`: the verdict rule, and a check that the compiled step follows
  the time-based schedule.

## Methods and model sizes

All methods use the phase0 Llama-style transformer with bf16 compute and tied fp32 embeddings.
The models form one family indexed by the width d (`phase2/max_model.py`): n_layers = n_heads =
d/64, and ffn = 8d/3 rounded to 64. Vocabulary: 8192 (data/tokenizer.json).

| method | weights and training state | settings taken from |
|---|---|---|
| float-adamw | fp32 weights + AdamW | phase0/train.py `RUNS["float-adamw"]` |
| bitnet | fp32 latent weights + AdamW, ternary STE | phase0/train.py `RUNS["ternary-bitnet"]` |
| lf-fused | int8 trits + trit2 accumulator, update inside the backward; AdamW on the float params | phase2/train_fused.py (`--acc trit2`, docs/rounding.md) |

**Sizing rule.** For each method and budget, use the largest d (a multiple of 64) whose training
peak stays at or below the budget. The peak is measured over 30 real steps at batch 1 × 512,
under `mx.set_memory_limit(budget)`, with no tolerance:
`uv run python -m phase2.run_equal_memory --verify 30 --budgets 2 1 0.5`.

The candidates came from `phase2/max_model.py`, which runs 3-step probes (raw data in
`runs/maxmodel/`). The longer check moved three of them down by one step of 64:

- lf-fused at 2 GB: d=896 peaked at 2.009 GB. Without a limit, it peaks at 2.08 GB, so under
  the limit it only stayed near 2 GB because MLX throttled it. d=832 peaks at 1.955 GB with or
  without the limit.
- bitnet at 0.5 GB: d=320 peaked at 0.5008 GB.
- lf-fused at 0.5 GB: d=384 peaked at 0.5012 GB.

| budget | float-adamw | bitnet | lf-fused | lf-fused / float params |
|---|---|---|---|---:|
| 2 GB | d=640, 54.8M, peak 1.836 | d=640, 54.8M, peak 1.797 | d=832, 115.6M, peak 1.963 | 2.1× |
| 1 GB | d=448, 20.7M, peak 0.944 | d=448, 20.7M, peak 0.923 | d=512, 29.1M, peak 0.871 | 1.4× |
| 0.5 GB | d=256, 5.3M, peak 0.357 | d=256, 5.3M, peak 0.399 | d=320, 8.7M, peak 0.398 | 1.6× |

Peaks are from `--verify 30`, in GB of 10^9 bytes, with the persistent state included. The next
size up (d + 64) exceeded the budget in every cell. A multiple of 64 is a coarse grid at these
sizes: at 0.5 and 1 GB, several methods leave 10–30 % of the budget unused. The sizes are in
`SIZES` in `phase2/run_equal_memory.py`.

## Batch size: batch 1 × 512 tokens for every method

**Rule: every method uses the same tokens per step, 1 sequence × 512 tokens, with no gradient
accumulation.** The model sizes above were chosen for that batch.

Why this rule:

1. **It is the regime the hypothesis is about.** lf-fused saves training state, which is a
   fixed cost per parameter. Activations grow with the batch and are the same for every method
   at a given d. A larger batch therefore shrinks every model and shrinks lf-fused's relative
   advantage the most. The brief names small batches as the setting ("Mind activation memory
   (small batches / checkpointing)"). At 2 GB and batch 1, lf-fused's activations already take
   1.65 of its 1.96 GB.
2. **Batch 1 trains well per token at these sizes.** Measured at d=384, with 1 minute each on
   the shared GPU (`scratch` runs, not kept), val loss at the end of the time budget:

   | | batch 1 | batch 4 |
   |---|---|---|
   | float-adamw | 2.859 at 1.73M tokens | 2.752 at 1.82M tokens |
   | lf-fused | 3.389 at 1.07M tokens | 3.126 at 1.93M tokens |

   At equal tokens the two batches give about the same loss. For lf-fused, batch 4 at 1.07M
   tokens gives about 3.43 by interpolation, against 3.39 at batch 1. In a 5-minute run, batch
   1 is well below the critical batch size. This agrees with the small-batch literature: Adam
   at batch size 1 is competitive per token (Marek et al. 2025, "Small Batch Size Training for
   Language Models").
3. **The same batch means the same data.** For a given seed, every method sees the same token
   stream in the same order, so the methods differ only in model size and optimizer.
4. **Gradient accumulation is not neutral.** The fused lf update applies each layer's trit
   update inside the backward pass, so there is no gradient buffer to accumulate into. For
   float-adamw and bitnet, an accumulation buffer would cost 4 B/param that their budget
   cannot pay.
5. **"Each method's largest batch that fits" is ill-defined.** d and the batch trade off
   against each other. Picking the best (d, batch) pair per method would amount to tuning on
   the test.

The known cost of this rule is that **batch 1 hurts lf-fused's throughput most**. Its trit
update is a per-step cost proportional to the parameter count and does not depend on the batch.
At d=384, going from batch 1 to batch 4 gave lf-fused 1.8× more tokens per second, against
about 1.05–1.4× for float-adamw. A "no" at batch 1 therefore does not rule out a "yes" at a
larger batch with smaller models. A follow-up arm at batch 4 would need its own `max_model`
probes and `--verify`. It is not part of this pre-registration.

## Fairness rules (implemented in `phase2/equal_memory.py`)

- **Same wall-clock training budget.** Each run trains for `--minutes` (5) of training time.
  Only the step calls are timed: forward, backward, update and `mx.eval`. Evaluation, batch
  construction and the first step are excluded. The first step does the tracing and
  compilation, and it is recorded separately as `first_step_s`. Training stops at the first
  step that crosses the budget.
- **Schedules follow the time budget, not a step count.** lr, weight decay and lf's gamma are
  functions of progress = training time used / time budget. This means:
  - every run warms up over the first 5 % of its time and finishes its decay exactly when the
    time runs out;
  - a 2.3× slower method is not left with a half-decayed learning rate;
  - a load spike mid-run does not desynchronize the schedule;
  - no calibration run is needed.

  The progress value is a compile input of the step. The test checks this: at the end of the
  budget, bitnet's lr and wd are 0, and a compiled step leaves the weights unchanged.
- **Same data, tokenizer and validation set.** Every run uses data/train.bin, data/valid.bin
  and data/tokenizer.json. Their sizes are recorded in each config.json. Batches are random
  512-token windows drawn by `np.random.default_rng(seed)`. Validation is the same fixed first
  131,072 tokens of valid.bin (256 windows) for every run and every evaluation, evaluated at
  batch 1 by default (the 0.5 GB results used batch 4). Its value does
  not depend on the evaluation batch size.
- **The seed controls init and data order.** `--seed` sets `mx.random.seed` before the model is
  built, which also drives lf-fused's stochastic rounding, and it seeds the batch sampler.
  MLX on the GPU is not bit-reproducible (docs/reproducibility.md): identical runs differed by
  up to 0.36 val loss at 1M tokens (docs/rounding.md). The seeds therefore measure the
  spread, and the verdict uses all of them.
- **Memory.** `mx.set_memory_limit(budget)` is set before the model is built. The limit is
  soft, so the true peaks are recorded. The training peak includes the persistent state and is
  tracked separately from the evaluation peak, with the peak counter reset around every
  evaluation. A run is **within budget** if its training peak ≤ budget × 1.005. The 0.5 %
  allowance only absorbs the soft limit's jitter: the sizes were chosen with no tolerance.
- **Logging.** At step 0, then every 30 s of training time, and at the end, log.jsonl gets one
  row: val loss, training time, tokens seen, steps, mean train loss since the previous row,
  lr / wd / gamma, the training peak, the evaluation time and the 1-minute load average. The
  analysis interpolates these rows to compare methods at any time point, or at equal tokens.
- **Order and machine load.** Runs go one at a time. Within a budget the runner goes seed by
  seed and rotates the method order (seed 0: F B L, seed 1: B L F, seed 2: L F B), so slow
  drift in machine load does not always land on one method. Before each run it checks the
  machine: the 1-minute load average, and the GPU's "Device Utilization %" from `ioreg`
  (median of 3 readings). If the load is above 8 or the GPU is above 50 %, it waits up to 30
  minutes, then stops. `--force` starts anyway, with a loud warning. Every run also records the
  machine state at its own start and end.

## Hyperparameters

All hyperparameters are the tuned phase0 / phase2 values, unchanged. None were re-tuned for
this experiment, so no method is tuned on the test. The values were tuned at batch 16 × 512.
At batch 1, all three methods train smoothly in the dry runs, with no divergence and no loss
spikes.

| | float-adamw | bitnet | lf-fused |
|---|---|---|---|
| optimizer | AdamW (0.9, 0.95), eps 1e-8 | AdamW (0.9, 0.95) on the latent fp32 weights | trits: accumulator EMA with gamma, flip at \|a\| > tau, SR to trit2 levels; floats: AdamW (0.9, 0.95) |
| peak lr | 6e-4 | 1.5e-3 | 1.5e-3 (float params) |
| lr schedule | linear warmup, cosine to 10 % | BitNet b1.58 two-stage: cosine to 0.6×, then from the midpoint 0.3× decaying to 0 | warmup, cosine to 10 % |
| weight decay | 0.1 (matrices) | 0.1 for the first half, then 0 | 0.1 (float matrices) |
| trit settings | - | - | gamma 3e-3 with the cosine schedule, tau 0.05, beta 0.99 |
| warmup | 5 % of the time budget | 5 % | 5 % |
| grad clip | global norm 1.0 | 1.0 | 1.0 (float params) |

Warmup is 5 % of the time budget for every method. For comparison, phase0 used 200 of about
6,100 steps (3 %), and the phase2 studies used 10 %.

## Pre-registered verdict rule

This rule was written before any real run existed. It is implemented in
`phase2/analyze_equal_memory.py` (`compare`, `verdict`).

- **Primary metric:** final val loss at the end of the time budget (5 minutes of training),
  with each seed counted separately. A run that diverges (NaN) counts as loss +∞ for its method.
  It is a result, not a discarded run.
- **Valid runs:** a run counts only if all of these hold:
  - it finished by time or NaN (not a crash or a timeout);
  - its training peak is within budget (≤ 1.005 × budget);
  - its start was quiet: 1-minute load ≤ 8 and GPU ≤ 50 %;
  - the mean 1-minute load at its evaluations is ≤ 8.

  An invalid run must be rerun: delete its directory and rerun the same command.
- **Per pair, lf-fused vs X, with 3 seeds each:**
  - **WIN** if lf-fused's *worst* seed beats X's *best* seed (max lf < min X);
  - **LOSS** if lf-fused's *best* seed is worse than X's *worst* seed (min lf > max X);
  - otherwise **INCONCLUSIVE**.
- **Per budget:**
  - **SUPPORTED** if lf-fused WINs against both float-adamw and bitnet;
  - **CONTRADICTED** if it LOSEs to at least one of them;
  - otherwise **INCONCLUSIVE**;
  - **INCOMPLETE** while any method has fewer than 3 valid runs.
- **What chance alone would give.** If the three methods were equally good and the 9 runs
  exchangeable, a WIN against one baseline would happen with probability 1/C(6,3) = 1/20. A
  SUPPORTED (lf-fused's 3 runs being the best 3 of all 9) would happen with probability
  1/C(9,3) = 1/84. The rule is strict on purpose: GPU run-to-run noise (0.36) and seed noise
  (up to 1.1 at 1M tokens) are larger than most effects seen in phase 2.
- **Reported but not part of the verdict:**
  - the curves at intermediate times;
  - val loss at equal tokens;
  - the mean gaps;
  - the trend across budgets: the brief's "does the gap close or widen with scale" is read from
    the 0.5 → 1 → 2 GB gaps, descriptively.

  Changing the metric, the time budget, the sizes or the rule after seeing data makes the
  result exploratory, and it must be reported as such.

## Commands

```sh
# 0. on main, with data/ present; check the sizes still fit (about 1 min, writes nothing)
uv run python -m phase2.run_equal_memory --verify 30 --budgets 2 1 0.5
uv run python -m phase2.run_equal_memory --list                 # the 9 runs at 2 GB

# 1. the experiment: 2 GB, float-adamw / bitnet / lf-fused, seeds 0 1 2, 5 min each
uv run python -m phase2.run_equal_memory --budgets 2

# 2. optional: the smaller budgets (the trend with scale)
uv run python -m phase2.run_equal_memory --budgets 1 0.5

# 3. the tables and the verdict
uv run python -m phase2.analyze_equal_memory --json runs/equal_memory/verdict.json
```

The runner is resumable. Rerunning the same command skips finished runs (those with a
summary.json). If the machine is busy, it stops with exit code 2. Outputs go to
`runs/equal_memory/<name>/` (config.json, log.jsonl, summary.json), plus
`runs/equal_memory/runner.jsonl`. These are git-ignored.

**Expected duration** at 2 GB: 9 runs × 5 min = 45 min of training. Evaluation adds about
0.3 / 0.5 / 0.8 min per run for float / bitnet / lf-fused (11 evaluations of about 3 / 6 / 9 s,
measured under load). Start-up and the gate add about 0.3 min per run. Total: **about 55–60
minutes**. The 1 GB and 0.5 GB budgets take about 50 minutes each, because their evaluations
are faster. All three budgets take about 2.7 hours.

## Dry run (harness validation, not a result)

One seed per method at 2 GB, with 1 minute of training each:
`uv run python -m phase2.run_equal_memory --budgets 2 --seeds 0 --minutes 1 --prefix dry- --out-dir runs/equal_memory_dry --wait 0 --force`.
The machine was busy during these runs (load 14–26, the GPU shared with other agents'
training), so the speeds are pessimistic and only roughly comparable:

| method (2 GB size) | steps/s | tokens/s | s/step | training peak (GB) | per evaluation | first step |
|---|---:|---:|---:|---:|---:|---:|
| float-adamw, d=640, 54.8M | 16.3 | 8,340 | 0.061 | 1.837 | 3 s | 0.4 s |
| bitnet, d=640, 54.8M | 15.0 | 7,670 | 0.067 | 1.800 | 6 s | 0.2 s |
| lf-fused, d=832, 115.6M | 7.0 | 3,600 | 0.142 | 1.955 | 9.5 s | 0.9 s |

Every run stayed within budget, the logs and summaries were written, and the analysis ran. It
excludes these runs as busy unless given `--include-busy`. Scaled to 5 minutes, the speeds give
about 4,900 / 4,500 / 2,100 steps, or about 2.5M / 2.3M / 1.1M tokens. lf-fused trains a 2.1×
larger model on about 0.45× the tokens. Whether that is a good trade is the question the
experiment answers.

A second dry run, at 0.5 GB (1 minute, seed 0, load 4–17), also stayed within budget. The
training peaks were 0.366 / 0.403 / 0.398 GB.

## Results: 0.5 GB, one seed (2026-10-09)

What was run:
`uv run python -m phase2.run_equal_memory --budgets 0.5 --seeds 0 --wait 10 --wait-total 10 --force`.
The runs used the sizes from the table above: float-adamw d=256 (5.3M), bitnet d=256 (5.3M)
and lf-fused d=320 (8.7M). These differ from the earlier `max_model` table (bitnet d=320,
lf-fused d=384). With no memory limit, those two sizes peak at 0.537 and 0.531 GB, so they do
not fit in 0.5 GB.

Conditions:

- The runner waited 4 minutes for another agent's GPU job to finish. No run was started with
  `--force` in effect.
- At its start, each run had a 1-minute load of 2.6–3.2 and GPU utilization of 0 %.
- The load at the evaluations stayed between 2.6 and 4.9. All three runs are valid under the
  pre-registered rules.
- One caveat: the GPU readings taken at the end of the runs showed 86–100 %, so another job may
  have shared the GPU during part of a run.

Total wall time was 20 minutes. Raw results are in `runs/equal_memory/`.

| method | d | params | final val loss | steps | tokens | steps/s | tokens/s | training peak (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| float-adamw | 256 | 5.3M | **2.259** | 38,185 | 19.6M | 127 | 65,200 | 0.366 |
| bitnet | 256 | 5.3M | **2.276** | 36,453 | 18.7M | 122 | 62,200 | 0.403 |
| lf-fused | 320 | 8.7M | **3.168** | 21,346 | 10.9M | 71 | 36,400 | 0.401 |

Val loss vs training time, with the tokens seen in parentheses:

| time | float-adamw | bitnet | lf-fused |
|---:|---|---|---|
| 30 s | 2.979 (2.2M) | 3.145 (2.0M) | 3.656 (1.1M) |
| 60 s | 2.761 (4.4M) | 2.919 (3.6M) | 3.493 (2.2M) |
| 120 s | 2.571 (8.0M) | 2.707 (6.8M) | 3.342 (4.5M) |
| 180 s | 2.432 (12.5M) | 2.490 (10.7M) | 3.248 (6.7M) |
| 240 s | 2.319 (15.9M) | 2.364 (14.7M) | 3.203 (8.9M) |
| 300 s | 2.259 (19.6M) | 2.276 (18.7M) | 3.168 (10.9M) |

Val loss at equal tokens: at 5.7M tokens, 2.682 / 2.761 / 3.276; at 10.9M tokens, 2.478 /
2.484 / 3.168.

**Verdict.**

- **Pre-registered rule: INCOMPLETE.** It needs 3 seeds per method, and this run has 1.
- **Single-seed reading.** Identical MLX GPU runs have differed by up to 0.36 val loss, so a gap
  smaller than about 0.4 is treated as inconclusive. lf-fused minus float-adamw = **+0.909**,
  and lf-fused minus bitnet = **+0.892**. Both gaps are more than twice that threshold.
- **Conclusion:** at 0.5 GB and 5 minutes, **lf-fused is clearly worse** than both baselines,
  even with one seed. The hypothesis is not supported in this setting. With 3 seeds, the
  pre-registered rule would return CONTRADICTED unless the seed spread turned out to be far
  larger than any seen so far.
- **float-adamw vs bitnet:** they differ by 0.017, which is within noise.

**The curves.** This part is descriptive and not part of the verdict.

- **lf-fused is not catching up.** Over the last minute, its loss fell 0.035 nats/min, against
  0.060 for float-adamw and 0.088 for bitnet. Over the last third of the run the rates were
  0.036, 0.078 and 0.105.
- **The gap widened over time.** It went from about 0.55–0.7 at 30–60 s to 0.9 at the end.
- **lf-fused is behind at equal tokens too**, by 0.69 at 10.9M tokens, so the gap is not only
  its lower throughput: 0.56× float's tokens/s, because the trit update is a fixed cost per
  step.
- **The bigger model did not help per token here.** lf-fused's 1.6× more parameters (8.7M vs
  5.3M) gave no per-token advantage. In earlier phases, lf-fused matched or beat BitNet at
  batch 16 on the 100m preset (phase 2). Here it does not, at batch 1 and on a small model.
- **What this does not separate:** batch 1 (with hyperparameters tuned at batch 16) may hurt
  the trit accumulator more than AdamW. The accumulator's per-step signal-to-noise ratio is
  lower at batch 1, and it has no per-weight second moment. This run cannot tell that effect
  apart from the small budget. The batch-4 d=384 check above, where lf-fused was also well
  behind float, points the same way.

One 2 GB float-adamw run (seed 0, 5 min, final val 2.737 at 2.46M tokens) finished before the
2 GB plan was cancelled. It is kept apart in `runs/equal_memory_2gb_aborted/` and is not part of
any result.

Harness note: in these runs lf-fused's *evaluation* peak (batch 4) was 0.56 GB, above the
budget. Evaluation does not affect training, but the default `--eval-batch` is now 1, so that
evaluation also stays within the budget.

## Known limitations

- **5 minutes is short.** It is about 1–2.5M tokens at 2 GB (11–20M at 0.5 GB). At around 1M
  tokens the losses still depend strongly on when a run leaves the early plateau
  (docs/rounding.md). The verdict covers
  this time budget only. A longer budget (`--minutes 20`) is the natural follow-up, under the
  same rule.
- **Batch 1 only** (see above).
- **Speed depends on the implementation.** lf-fused's speed is that of the current MLX
  implementation (phase2/fused.py), not of an optimized kernel. The comparison measures these
  implementations on this machine.
- **The memory limit is soft.** The sizes come from a 30-step check. A long run could still
  creep over the budget, for example through fragmentation. The within_budget flag catches
  that, and such runs are rerun at d − 64.
- **No activation checkpointing for any method** (phase2/checkpoint_fused.py exists but has
  not been validated on the GPU). Checkpointing would shift every method's size and favor
  lf-fused. It would be a separate arm.
