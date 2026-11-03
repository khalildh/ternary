# A growth schedule for the next d768 pretraining run

**Status: planned.** The numbers below are a cost model from the docs' measured speeds and the small-scale growth
results; the gate experiment at the end decides whether the real run uses it.

Exact growth ([grow.md](grow.md)) turns a checkpoint into a wider / deeper model that computes the same function,
and [growth_experiments.md](growth_experiments.md) measured what a growth ladder buys at d32-d128 on fineweb-edu:
**a given loss for ~2x less compute, and no better loss for the same tokens**. The saving is proportional to how
much of the training ran at the reduced size (a full ladder 2.0-2.25x, a single late rung 1.26x). The next d768
run (next6's shape: d768 L12 H8 F80, two-level head, trit E; ~1.2 B tokens at 4096 per step) has never used it.
This is the plan for doing so, and the one experiment that has to pass first.

## The ladder

Three stages, growing width and depth together (the measured lesson: never let depth run ahead of width; the bad
shapes had D / L = 4, these sit at 48-64), F fixed at 80 (`--ffn` was measured not worth using for speed), the
tokenizer, group map and corpus fixed throughout (one corpus: no replay needed).

| stage | model | D / L | parameters (body) | tok/s (M4 Pro, idle GPU) | how it starts |
|---|---|---|---|---|---|
| 1 | d192 L4 | 48 | ~2.4 M | ~68 k | from scratch |
| 2 | d384 L8 | 48 | ~19 M | ~16 k | `grow` stage 1: `--dmodel 384 --heads 4 --layers 8 --opt keep` |
| 3 | d768 L12 | 64 | ~114 M | ~4.2 k | `grow` stage 2: `--dmodel 768 --heads 8 --layers 12 --opt keep` |

Speeds: d192 and d384 from docs/integer_hybrid.md "Speed" (4-layer runs at seq 256), scaled by layer count; d768
from docs/gpu_training.md's profile (4096 tokens in 986 ms). The seq-256 figures flatter the small stages (attention
is cheaper there); the ladder should run every stage at the final batch shape (4 x 1024), so expect the small
stages 10-30 % slower than the table.

Both widenings go through the base width D0 = 192 (the norms' divisor, the cube's sqrt): a grown model grown again
keeps its D0 (`tests/test_grow.py::test_dmodel_twice_and_kvq1`), and a model with D0 != D trains bit for bit as the
spec in every path. The d32 -> d64 -> d128 ladders ran that way.

## Cost model

Per-token cost per layer c(d) from the speeds above: c(768) = 2.0e-5 s, c(384) = 7.6e-6, c(192) = 3.7e-6. For a
1.2 B-token budget split across the stages:

| split of the tokens (stage 1 / 2 / 3) | wall | vs 79 h from scratch |
|---|---|---|
| 10 / 20 / 70 % | 60 h | 1.32x |
| 20 / 30 / 50 % | 47 h | 1.70x |
| 25 / 35 / 40 % | 40 h | 1.98x |

The small-scale result says the loss at equal tokens does not depend on the split (−0.017, +0.0095, −0.0032 against
sd 0.0019 across three comparisons, straddling zero), so the aggressive split is what the measurements license. Two
reasons to start conservative anyway: those runs were 10-100 tokens per parameter on a 2-9 M-parameter body with
V = 19683, and next6's regime is ~10 tokens per parameter on a 114 M body with a 3^11 vocabulary (the same
undertrained end of the range, which is reassuring, but the body is 50x bigger and the embedding dominates); and
a stage-1 model that is "finished" on the corpus loses plasticity (next_pretraining.md "Grow as you learn": stop
at good, not at the last fraction of a nat).

## Rules from the measurements

- **Grow during the stable phase of a wsd run, never in or just before the decay.** New units start at exactly zero
  output; after a decay alone a grown layer has recovered 26-61 % of its from-scratch gain and looks damning, after
  a proper stable phase the gap closes. Judge a growth step only after its post-growth stable phase.
- **`--opt keep`.** Worth 0.019 over four rungs, more as the model deepens.
- **`lr_layers=` cube x2 through the post-growth stable phase** (the grown layers' `C`): the inherited row scale
  collapses to 0.43 of the established layers' after growth; a x2 through the stable phase lands it at exactly 1.00
  for 0.2 sd. It buys no quality (inertness is a correlate, not the cause), but it costs nothing and removes a
  confound from the gate's comparison. Not x4, not during the decay (+2 to +27 sd).
- **`wcap=268435456`** for anything past ~50 M tokens (a row-scale runaway killed a run at 51.7 M on the 2^29
  guard; bit-identical when nothing clips).
- **The warmup after growth does not matter** (`warmup_tokens=0` vs 1 M: 0.33 sd); restart the schedule with a
  short warmup or none.
- Growth `--check` on every rung: the grown checkpoint's logits must equal the source's integer for integer (every
  rung in the small runs did; the real d768 L12 -> L24 / d960 growths did on 6.3 M logits).

## Commands (the Mac)

```sh
B=./examples/hybrid_int_train
# stage 1: d192 L4 from scratch, stable (wsd, no decay), the final batch shape
$B train runs/g1 dim=192 heads=2 layers=4 ffn_dk=80 vocab=177147 seq=1024 batch=4 head=two groups=data/next/groups.npy \
    data=data/next-pile sched=wsd tokens=120000000 wcap=268435456 seed=1
# grow to d384 L8 (exact; --check compares K random windows of logits), continue the stable phase
uv run python -m grow runs/g1/step_NNNNN runs/g2-init/step_NNNNN --dmodel 384 --heads 4 --layers 8 --opt keep --check 3
$B train runs/g2 from=runs/g2-init/step_NNNNN from_opt=1 data=data/next-pile sched=wsd warmup_tokens=0 \
    tokens=240000000 lr_layers=<new layers>.C:2 wcap=268435456
# grow to d768 L12, the rest of the budget, then the decay as next6's
uv run python -m grow runs/g2/step_MMMMM runs/g3-init/step_MMMMM --dmodel 768 --heads 8 --layers 12 --opt keep --check 3
$B train runs/g3 from=runs/g3-init/step_MMMMM from_opt=1 data=data/next-pile sched=wsd warmup_tokens=0 \
    tokens=840000000 decay=0.2 lr_layers=<new layers>.C:2 wcap=268435456
```

`<new layers>` are the new layers' indices in the grown model: `grow` logs the layer list with the new ones marked
`+` (`layers 0 0+ 1 1+ ...` under `--where interleave`, the default), and a new layer's index is its position in
that list, so d192 L4 -> L8 gives `1.C:2,3.C:2,5.C:2,7.C:2`. The multiplier is dropped at the decay. `lr=` as next6's peak at each stage (the default 2e-3 · 192 / D scales it with
width; check it against next6's `lr=268435` at d768).

## The gate (before the real run)

One experiment answers whether the small-scale result carries to this regime: **does a grown d384 L8 match a d384
L8 trained from scratch at equal tokens, on data/next-pile with the 3^11 tokenizer and the two-level head?**

| arm | tokens | wall (est.) |
|---|---|---|
| A: d192 L4 for 40 M, grow, d384 L8 for 80 M (stable, cube x2), 20 M decay | 140 M | ~2.5 h |
| B: d384 L8 from scratch, 120 M stable, 20 M decay, same data order | 140 M | ~2.4 h |
| C: B at equal wall to A (~100 M tokens) | ~100 M | ~1.7 h |

Two seeds each (the d384 seed spread at this length is not known; d64 gave sd 0.0019, and research_status.md
quotes 0.05-0.3 for 1 M-token runs, which is the wrong regime), full validation, ~13 h of an idle GPU in all.

- **Adopt the ladder** if A − B <= 0.01 nats at equal tokens (the small-scale finding) and A < C (growth beats
  from-scratch at equal wall, the point of it). Use the 20 / 30 / 50 split for the real run; move toward 25 / 35 / 40
  if A − B is within noise.
- **Drop it** if A − B > 0.03: the regime differs (the embedding, the vocabulary, the 50x body), and the real run
  starts at d768 as before. Nothing else in the plan needs revisiting, since every other rule was measured on the
  grown model's own dynamics, not the regime.
- In between: run the real ladder with the 10 / 20 / 70 split (1.3x, little exposure) and compare its d768 phase's
  loss curve against next6's at the same token counts before deciding the split for the run after.

## What is not covered

- The long-context phase ([long_context_phase.md](long_context_phase.md)) is unchanged: it starts from the finished
  d768 model.
- Growing F: exact and available, measured not to pay for speed; capacity only.
- MoE as a growth step: measured 0.3 behind dense at this scale (growth_experiments.md section 4); not in the ladder.
- The curriculum half of "grow as you learn" (different corpora per stage, with replay) is a separate question; this
  schedule keeps one corpus so that the gate measures growth alone.
