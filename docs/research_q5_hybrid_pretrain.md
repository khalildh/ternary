# Q5: should the next pretrain be the dense-plus-sparse hybrid?

Question: [transcoder.md](transcoder.md) "Next steps 1" proposes pretraining a hybrid (the dense triadic FFN kept,
plus a sparse ternary-code cube in 2-4 layers) because sparse cubes matched the layer-6 FFN at 1/5 of its FLOPs. Is
that evidence strong enough to make the next (integer, d768) pretrain the hybrid? (The task also names an
"FFN-reclaiming" idea; no file in the repo, its history or the brief uses that word. I read it as the same proposal:
move FFN capacity into a sparse memory that is cheap to read, and spend the FLOPs saved somewhere else.)

**Answer: no-go for the next integer pretrain.** A cheap MLX pilot on the Mac is optional (config and kill
criterion below), and the evidence here says it will most likely be killed.

1. The transcoder result compares FLOPs per token after 3-5M tokens. The transcoders' own curves say dense
   overtakes there.
2. In tiny LMs pretrained from scratch at matched forward FLOPs (5 seeds), the hybrid's lead is small and does not
   last:
   - 1M tokens: −0.039 nats.
   - 3M: −0.008 ± 0.011.
   - 10M: median −0.030, but one seed in five diverged (+0.084).
   - 18M, 2 seeds: the hybrid is behind on both, +0.106 / +0.278 without weight decay on the cube, and −0.015 /
     +0.091 with it.
3. Training is fragile. Without weight decay the cube degrades late in training.
4. The integer trainer has no sparse-cube kernels. It would need a gather forward, a sorted-scatter backward and
   SR updates on the visited cells.
5. A sparse cube wins at equal FLOPs by spending 10-40× the FFN's parameters. The project bets on winning at equal
   memory, and a sparse cube works against that.

| part | file |
|---|---|
| `--sparse N,K` (sparse triadic FFN: add / replace, shared cube, cube weight decay), `--val-points`, `--log` | `triadic/train_memory.py` (MLX; the Mac pilot runs this) |
| the Mac sweep driver (arms, budgets, report) | `triadic/q5_sweep.py` |
| the CPU check: the same LM in JAX with a WSD schedule (one run, several budgets) | `triadic/q5_jax.py`, `triadic/q5_run.sh` |
| a local corpus when TinyStories is unreachable (Python source + repo Markdown, BPE) | `triadic/q5_corpus.py` |
| all CPU results (one JSON line per run: args, params, FLOPs, val per budget, train curve) | `triadic/results/q5_cpu.jsonl` |

## (a) Audit of the transcoder evidence

What was measured ([transcoder.md](transcoder.md): the layer-6 sweep and the table for layers 0 / 11):

- **Token counts.** Each transcoder trained on 3-5M rows, with one seed each:

  | run | training rows | dump |
  |---|---|---|
  | layer 6, most transcoders | 5M | 8.4M rows (0.6 epoch) |
  | layer 6, sparse n512 k16 | 4.5M | same |
  | layer 6, dense F 256 | 3.5M | same |
  | layers 0 / 11, sparse n512 k16 | 3M | 4.2M rows |
  | layers 0 / 11, the others | 5M (1.2 epochs) | 4.2M rows |

- **What "matched at 1/5 the FLOPs" compares.** Two transcoders at layer 6, trained on about the same number of
  tokens:

  | transcoder | forward FLOPs/token | params | FVU | spliced Δloss |
  |---|---|---|---|---|
  | sparse n512 k16 | 1.97M | **202M** | 0.188 | +0.0079 |
  | dense F 80 (the model's shape) | 10.1M | 5.0M | 0.165 | +0.0080 |

  - Training compute, parameters and memory are not matched.
  - At equal forward FLOPs the sparse cube did win clearly: the FLOP-matched dense F 40 (2.6M FLOPs) reached only
    0.335.
  - At equal parameters it lost badly: dense F 256 reached 0.056, and a sparse cube at the FFN's own 4.6M
    parameters reached 0.529.
  - The FLOP count leaves out the selection, the gather and its scatter backward. transcoder.md's Metal estimate
    puts the sparse training forward at ~3 ms per layer, limited by memory bandwidth, "comparable to the dense
    GEMM". So the 5× FLOP saving is not a 5× wall-clock saving in training.
  - The n512 cube also needs ~1 GB of training state per layer (12 GB for 12 layers).
- **The spliced-loss difference is in the noise.** +0.0079 vs +0.0080, on 65536 tokens, at a layer whose whole FFN
  is worth 0.026 nats (mean ablation). Where the FFN matters, dense won: layer 0 +0.023 vs +0.031, layer 11 +0.018
  vs +0.032.
- **The curves predict that dense overtakes.**
  - The target favours dense. The transcoder imitates a function that the dense F 80 form represents exactly (the
    checkpoint's own weights give FVU 0.0003), so dense F 80's floor is ~0 and sparse's is not.
  - More important is the slope. I fit power laws to the logged training-FVU curves at 25 / 50 / 80% of the
    tokens, before the lr decay:

| transcoder | fwd FLOPs | FVU 25 / 50 / 80% | slope b (FVU ∝ t^−b) | FVU extrapolated to 10M / 30M rows |
|---|---|---|---|---|
| dense F 80 | 10.1M | .356 / .249 / .183 | **0.57** (local 0.52 → 0.66) | 0.109 / 0.058 |
| dense F 256 | 101M | .185 / .099 / .062 | 0.94 | 0.019 / 0.007 |
| sparse n256 k8 | 0.88M | .339 / .300 / .292 | 0.13 (0.18 → 0.06) | 0.259 / 0.224 |
| sparse n512 k16 | 1.97M | .222 / .193 / .175 | **0.20** | 0.142 / 0.113 |
| topk-mlp m3264 | 5.1M | .444 / .391 / .374 | 0.15 (0.18 → 0.09) | 0.326 / 0.276 |

  - At 80% of the budget (3.6-4M rows), dense F 80 (0.183) and n512 k16 (0.175) were already level, and the sparse
    slopes were flattening. The "match" is the crossing point.
  - Extrapolated, dense F 80 is ~25% better at 10M rows and ~2× better at 30M.
  - The equal-FLOPs dense baseline (F 40) logged no curve. If it learns at F 80's rate (0.335 at 5M, so ~0.22 at
    10M and ~0.12 at 30M), it crosses n512 k16 (~0.16 / ~0.13) at roughly 20-30M rows.
  - So even at equal FLOPs, the transcoder data predict that the sparse advantage is gone within ~10× the measured
    budget. That is far below the 1B tokens of the d768 pretrain.
  - transcoder.md's own caveat says the same: "the gap at equal tokens would likely widen with more training rather
    than close", and "the dense runs were still improving fastest".
- **A transcoder is not a pretraining test.** It fits a fixed map that a dense model learned. In pretraining, the
  residual stream adapts together with whatever the FFN can express cheaply, which can cut either way. Hence (b).

## (b) CPU scaling check: tiny LMs pretrained from scratch

**Model.** The model of `train_memory.py --mixer attn --ffn tri`: RoPE attention plus the triadic FFN
(l2-normalized codes x, y of size F, out = √D (x ⊗ y) C). The sparse arms add transcoder.md's sparse triadic FFN,
trained inside the LM:

- ternary top-k of n codes per side, selected on pre divided by its batch RMS;
- straight-through backward;
- per-latent gains;
- only the k² active cells of an n × n × D cube are read.

I re-wrote it in JAX for the container (`triadic/q5_jax.py`), because MLX's Linux CPU backend ran at ~0.4 GFLOP/s
here. On the Mac, MLX `train_memory.py --sparse` is the same module.

**Training setup.**

- Shape: D 64, 4 layers, 4 heads, T 128, batch 16 (2048 tokens per step).
- Optimizer: AdamW, lr 3e-3, weight decay 0.1, gradient clip 1. Cube weight decay is 0 unless the arm says "wd".
- Schedule: WSD. Warmup is 2% of the run, then the lr stays constant. For each budget B, a branch taken from the
  constant-lr run at 0.8 B decays the lr to 0.1× over the last 20% of B. One run gives several budgets.
- Seeds: a seed sets both the initialization and the batch stream, and it is the same for every arm. So the
  differences between arms with the same seed are paired.
- Corpus: the container has no TinyStories or FineWeb (Hugging Face is blocked), so `q5_corpus.py` builds one from
  local text. It is Python stdlib and site-packages source plus the repo's Markdown: 19.5M train / 1.35M valid
  tokens, BPE 1024, files hashed into the splits. So 18M tokens is ~0.9 epoch.
- Val: the first 131k tokens of valid.
- F 24 at D 64 gives the FFN about the same share of the block as in the d768 model (2F²D / 8D² ≈ 2.2; d768 with
  F 80: 2.1).

**Arms.** Forward FLOPs per token use transcoder.md's count. The head, 2 · 1024 · 64 = 0.13M, is part of each
total.

| arm | params | fwd FLOPs/token (FFN) | s/step on CPU (shared) |
|---|---|---|---|
| dense F 24 (reference) | 0.29M | 0.647M (0.319M) | 1× |
| **dense F 29** (= the hybrid's FLOPs) | 0.36M | 0.788M (0.460M) | 1× |
| **hybrid**: F 24 + sparse n256 k8 in layers 1, 2 | 8.75M | 0.795M (0.467M) | 1.4-1.7× |
| sparse only: n256 k16 in every layer, no dense FFN | 17.0M | 0.721M (0.393M) | ~6× |

**Val loss.** Each cell lists one value per seed, in the order of the seeds named.

| budget | dense F 29 | hybrid (cube wd 0) | hybrid, cube wd 0.1 | dense F 24 | sparse only |
|---|---|---|---|---|---|
| 1M | 4.030, 3.986 (s0, s1) | 3.977, 3.961 | | 4.041 (s0) | 3.995 (s0) |
| 3M | 3.556, 3.555, 3.581, 3.560 (s0, s1, s3, s4) | 3.544, 3.547, 3.588, 3.541 | | 3.546 | **3.761** |
| 10M | 3.241, 3.185, 3.223, 3.232, 3.219 (s0-s4) | 3.209, **3.268**, 3.193, 3.219, 3.182 | 3.143 (s1) | 3.267 | |
| 18M | 2.892, 2.906 (s1, s4) | **3.170, 3.012** | **2.983, 2.891** | | |

**Gap: hybrid minus the FLOP-matched dense F 29**, paired by seed. Negative means the hybrid is better.

| budget | per seed | summary |
|---|---|---|
| 1M | −0.053, −0.025 | mean −0.039 |
| 3M | −0.012, −0.008, +0.007, −0.019 | mean −0.008 (sd 0.011) |
| 10M | −0.032, **+0.084**, −0.030, −0.013, −0.037; wd: −0.042 (s1) | median −0.030; mean −0.006 |
| 18M | **+0.278** (s1), **+0.106** (s4); wd: **+0.091** (s1), −0.015 (s4) | the hybrid is behind on 3 of 4 runs |

### Reading

- **The lead is small, and it does not grow.** The sparse arms learn fast early: at 1M tokens both lead.
  - Their codes behave like token identity: in transcoder.md, the same token id shares 10.8 of 16 code entries. A
    large table of independently addressed cells can store frequent corrections immediately.
  - By 3M tokens the lead is −0.008 ± 0.011, which is noise.
  - At 10M it is back to about −0.03 on the healthy seeds. At 18M it is gone or reversed on both seeds run that far.
- **What happens after 10M.** On the paired training batches, the hybrid stays ~0.06 better through ~12M tokens on
  seed 4. On the val files its lead is only half that. Without cube weight decay, the training-batch lead then
  disappears too (seed 1: from 12M the hybrid is worse on its own training batches), so the cube itself degrades.
  Weight decay 0.1 on the cube prevents the worst of it (seed 1 at 10M: +0.084 → −0.042), but at 18M seed 1 is
  still +0.091 behind.
- **Sparse only is a clear loss once trained.** It is −0.035 at 1M and +0.205 at 3M against dense F 29, and ~6×
  slower per step. This agrees with transcoder.md's per-layer gap and with layer 0's FFN building the residual.
- **Seed noise.**
  - Dense F 29 alone varies by 0.044 between seeds at 1M, 0.026 at 3M and 0.056 at 10M (the batch streams differ).
  - The paired gaps are tighter, except where a hybrid run degrades.
- **Cost.** The hybrid carries 24× the dense model's parameters (8.75M vs 0.36M), and runs 1.4-1.7× slower per step
  on CPU. That is the gather / scatter-add cost the FLOP count leaves out.

### Caveats

- The width is tiny (D 64). The cube's encoders cost 4nD, a larger share than at D 768.
- There is one corpus, and it is code-heavy text (Python source), not TinyStories or the mix corpus.
- Seed counts: 2-5 seeds per budget, and only 2 seeds at 18M.
- Training is float, not integer.
- The schedule is a WSD branch, not separate cosine runs.
- The lr was not tuned per arm. The cube may want a different lr or weight decay, since its cells see
  (k/n)² = 1/1024 of the tokens.
- 18M tokens is close to one epoch of this corpus.
- None of these is likely to turn "−0.03 at best, then reversing" into the lasting win of several hundredths that
  would justify new integer kernels. The d384 pilot below checks the gap at the real width and corpus, if it is
  worth a few GPU hours.

## (c) Recommendation

**No-go** on making the next integer pretrain (d768, `examples/hybrid_int_train`) the hybrid:

1. **The evidence is weak.** It is a FLOPs-per-token win at 3-5M tokens, and both the transcoders' own curves and
   the from-scratch runs here show it eroding with tokens.
2. **Training is fragile.** In from-scratch training, the hybrid's lead at matched FLOPs is ≤ 0.04 nats and
   unstable. Without cube weight decay it degrades late in training.
3. **It is expensive to build and to train.** The integer path needs new kernels (sparse forward gather,
   sorted-scatter backward, SR updates on visited cells), and an n512 layer needs ~1 GB of training state.
4. **It runs against the project's thesis.** `ternary_project_brief.md` bets on winning at a fixed memory budget.
   At equal memory the sparse cube loses badly (transcoder.md: 0.529 vs 0.165 FVU at equal parameters).

Pretrain the dense model, and use the FLOPs elsewhere (more tokens; more width / F).

**Optional pilot on the Mac** before anyone builds integer kernels for this, at the real width and corpus. It
should take about 2-4 GPU hours: train_memory.py ran the d384 hybrid at ~56k tokens/s, and the cubes add a gather.

```sh
# d384, 4 layers, F 56 (the d384 hybrid of triadic/README.md section 36, two-trit K / V cache).
# Arms: dense F 56; dense F 61 (= the hybrid's 23.6M forward FLOPs/token);
#       hybrid F 56 + sparse n512 k16 in layers 1, 2 (cube weight decay 0.1, train_memory's default).
uv run python -m triadic.q5_sweep --log runs/q5/mac.jsonl --corpus tinystories \
    --arms dense,dense_m,hybrid --tokens 1e7,3e7,1e8 --seeds 0 \
    --dim 384 --layers 4 --heads 4 --ffn-dk 56 --ffn-dk-m 61 --sparse 512,16 --sparse-layers 1,2 \
    --lr 1e-3 --batch-size 8 --seq-len 256 --mem-gb 24 --extra "--kv-levels 4 --kv-scale max --sparse-wd 0.1"
uv run python -m triadic.q5_sweep --log runs/q5/mac.jsonl --report
# One arm by hand:
uv run python -m triadic.train_memory --mixer attn --ffn tri --kv-levels 4 --kv-scale max --dim 384 --layers 4 \
    --ffn-dk 56 --sparse 512,16 --sparse-layers 1,2 --sparse-wd 0.1 --tokens 1e8 --lr 1e-3 --mem-gb 24 \
    --val-points 10 --log runs/q5/mac.jsonl --corpus tinystories
```

- The two n512 cubes hold 2 × 100M float parameters, ~3.2 GB with AdamW state; hence `--mem-gb 24`.
- Use `--corpus mix` for the d768 pretrain's corpus.
- The sweep runs each budget as its own cosine run, and `--val-points 10` logs the curve.

**Kill criterion.** The gap is val(hybrid) − val(dense F 61); negative means the hybrid is better. Run one seed,
and add seeds 1-2 at the budget where you decide if |gap| < 0.02.

- **Abandon** if any one of these holds:
  - At 30M tokens the gap is > −0.01, i.e. within seed noise.
  - The gap at 100M is smaller in magnitude than at 30M. A line in log10(tokens) through the 30M / 100M points then
    reaches 0 before 1B tokens, the d768 pretrain's budget.
  - The hybrid's val curve rises, or its gap jumps by > 0.05 between checkpoints (the late degradation seen here).
  - The hybrid's tokens/s is < 0.8× dense F 61's, and its gap at 100M is smaller than what dense gains from that
    many more tokens (read it off the dense curve).
- **Proceed to integer kernels** only if all of these hold:
  - the gap at 100M is ≤ −0.02;
  - the gap is not shrinking from 30M to 100M;
  - the hybrid runs at ≥ 0.8× dense's throughput.

  If so, also run the shared-cube variant (`--arms hybrid_sh`; Memory Layers at Scale share one pool of values),
  since a shared cube is what would make the integer training state affordable at d768.

Expected outcome, from (a) and (b): abandon at the 30M check.

## Reproducing the CPU runs

```sh
uv run python -m triadic.q5_corpus --name pysrc1k --vocab 1024          # data/pysrc1k (git-ignored)
uv venv jaxenv && uv pip install --python jaxenv/bin/python "jax[cpu]" numpy tokenizers
J=jaxenv/bin/python sh triadic/q5_run.sh 1e6,3e6,1e7 0               # four arms, seed 0
jaxenv/bin/python -m triadic.q5_jax --corpus pysrc1k --dim 64 --layers 4 --heads 4 --seq-len 128 \
    --batch-size 16 --ffn-dk 24 --sparse 256,8 --sparse-layers 1,2 --sparse-wd 0.1 --budgets 1e7,1.8e7 \
    --seed 1 --name hybrid24wd --log runs/q5/log.jsonl                # e.g. the wd hybrid, seed 1
```
