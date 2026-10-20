# Masked and block diffusion in the integer hybrid

**Status: provisional.** The objective is measured only on tiny models (d64, 2 layers, a byte-level corpus of this
repo's docs, on a CPU: the numpy spec and the compiled trainer, one seed). The trainer side (spec, tensor code, gpu kernels) is checked bit for
bit, but no real-scale run exists yet: the fine-tune of the trit-E d768 model and the decoder timings below decide it.

One model, two kinds of inference: the autoregressive (AR) mode the hybrid has, and a diffusion mode that fills masked
positions in parallel. Both are the same weights with a different attention mask, so a checkpoint trained with
`mixed=` still runs in the AR decoder, the chat harness, modelbench and `lens/` as it is. Background: Mercury
(Inception Labs 2025, arXiv:2506.17298: a commercial diffusion LLM, a Transformer generating coarse to fine; the method
is SEDD, Lou, Meng & Ermon 2023), Dream / LLaDA (masked diffusion, Dream adapted from an AR checkpoint), BD3-LM (block
diffusion: AR over blocks, diffusion within a block).

## What the tiny model says

`scripts/research_diffusion/masked_diffusion.py`: the integer spec trains the same model (d64, 2 layers, 2 heads, F
12, T 64, B 8; 2.0M characters of `docs/*.md` and READMEs as bytes, V 97) as AR, as full-window masked diffusion
(bidirectional attention, k ~ U{1..T} of a window masked, T / k weights, no cap) and mixed (alternating steps). The
diffusion number is the any-order bound E_k[mean CE of the masked], an upper bound of its NLL, comparable with the AR
loss (nats per character, validation, 64 windows):

| model | AR val | diffusion val (bound) | steps |
|---|---|---|---|
| AR | **1.839** | — | 3000 |
| diffusion | — | 2.728 | 3000 |
| mixed | 2.031 | 2.679 | 3000 (1500 + 1500) |
| mixed | 2.010 | **2.651** | 6000 (3000 + 3000) |

- One model does both. Its AR mode costs **0.17 nats** at the same AR steps (2.010 vs 1.839), and doubling the run
  barely moved it (2.031 → 2.010) while the AR model kept improving: at d64 the two objectives compete for capacity.
- The diffusion mode **gains** from sharing: 2.651 against 2.728 at the same diffusion steps (and 2.679 with half of
  them). AR training helps the masked objective, as Dream / LLaDA's AR initialization suggests.
- Full-window diffusion is far behind AR here (0.89 nats) and its samples need many steps: at 4-16 denoising steps
  they are letter soup, at 54 they reproduce the docs' markdown table structure but no words; AR's are near-words.
- Caveats: one seed, d64, a 2M-character corpus, uncapped T / k weights (the windows with one or two masked tokens
  saturated up to 70 values of a step; the trainer caps the weight at 8).

## End to end in the trainer (x86-64, CPU)

The compiled tern trainer (`TERN_DEVICE=cpu`) on the same byte corpus: d64, 2 layers, F 12, AR windows of 256 (B 4),
2000 steps (2M tokens, one epoch), AR-only against `mixed=2 dlen=64 dblock=16 mask_id=96` (diffusion on 64-token
windows doubled to 128; the plan's 4096 / 1024 ratio), seed 1. Validation, nats per character:

| run | AR val | block-diffusion `vald` (bound) |
|---|---|---|
| AR only | **1.878** | — |
| mixed | 2.067 | 2.660 |

The AR cost is 0.19 at equal compute and ~0.0 at equal AR steps (the AR run's step 1000: 2.073); the block bound
(2.66) is much closer to AR than the full-window one of the spec experiment (2.73 against 1.84), as a block reads a
clean causal prefix. Samples (`scripts/research_diffusion/bd3_sample.py`: 8 prompts of 16 characters, 48 generated,
temperature 0.8, blocks of 16 unmasked by confidence; the AR-only model judges each continuation by its AR loss):

| generator | judge loss | forwards per token |
|---|---|---|
| AR-only model, AR | 1.61 | 1 |
| mixed model, AR | 2.32 | 1 |
| mixed model, block diffusion, 1 / 2 / 4 steps per block | 4.78 / 3.79 / 2.87 | 0.06 / 0.13 / 0.25 |
| mixed model, block diffusion, 16 steps per block | 1.58 (degenerate) | 1 |

At 16 steps the confidence order collapses into runs of spaces ("t the thhe g          -        "), which the judge
finds very likely: the judge loss is not a quality measure there (the AR-only model, never trained for diffusion,
fills every block with spaces and scores 1.80). At 1-4 steps the samples are letter statistics with few words; AR
samples have near-words. A sampler with remasking or a confidence floor, and a judge that penalizes repetition, are
needed before reading more into this table.

Step times on this CPU: an all-diffusion run (`mixed=1`) trains at 3310 tokens/s against AR's 2633 (the doubled
windows' attention is lighter, as expected). The decoder (`hybrid_int_gen`, the AR-only checkpoint, 200 steps): 1
row 0.76-0.91 ms per step, 4 rows 2.6-2.7, 8 rows 8.7-9.8, 16 rows 15-22, 32 rows 20-27: on a CPU at d64 a row costs
about what a step costs, so block diffusion cannot win here. The criterion below is about the Mac's GPU at d768,
where one row is latency (8 rows 2.2x one row) and is still to be measured.

## Speed: why blocks, and the kill criterion

Full-sequence diffusion is not a speed win for this model. Every denoising step is a forward over the whole output
(bidirectional: no KV cache): with the decoder's numbers (d768, M4 Pro, docs/integer_hybrid.md "Decoding": 1.65 ms per
token single-stream, batched prefill ~0.2 ms per position) 256 tokens take ~0.42 s AR and ~3 s as 64 diffusion steps of
~50 ms; diffusion breaks even at ~8 steps, where the quality collapses.

Block diffusion keeps the KV cache: blocks are generated left to right, the tokens of a block in a few parallel steps
that read the cached earlier blocks. It wins only if a step over k rows costs less than k / (steps per block) AR steps.
The decoder's measured rows (independent sequences; a block of one sequence should cost about the same):

| rows per step | tok/s | ms per step |
|---|---|---|
| 1 | 600 | 1.65 |
| 8 | 2250 | 3.6 |
| 32 | 2550-2850 | ~11.8 |

So 16 tokens in 4 steps of 16 rows (~6-7 ms each) is about 16 AR steps (26 ms): break-even; 8 tokens in 2 steps
(~7 ms vs 13 ms) is ~1.8x, 16 in 2 ~2x, both aggressive for quality. **Kill criterion, before any training run:** time
one decoder step at 1, 4, 8, 16 rows of one sequence on the trit-E model; if 16 rows cost more than ~4x one row, block
diffusion cannot beat AR at 4 steps per 16-token block and the speed case is dead (infilling and editing remain).
Self-speculative decoding (the diffusion mode drafts k tokens, one causal k-row pass verifies them: output = AR's) is
the alternative to compare; it depends on the same k-row step cost.

## The design

**Masks** (`tern/intref_hybrid.py` `Cfg.mask` / `mask_block`; `hybrid_int_model.tern` `amask`; the kernels' `allow`):

| mask | query i attends to key j |
|---|---|
| causal | j <= i (the AR model) |
| full | every j |
| block | j / b <= i / b (block-causal) |
| bd3 | the doubled window: rows 0..L-1 the clean tokens (causal), rows L..2L-1 their noisy copy; a noisy i attends to its own noisy block ((j - L) / b == (i - L) / b) and the clean copies of the earlier blocks (j / b < (i - L) / b) |

The clean copy is ordinary causal, so at inference a block's context is exactly the AR decoder's KV cache of the
prefix, and the noisy copy never sees its own clean block or a later one (`tests/test_hybrid_bd3.py` checks both: the
clean rows' logits equal a causal forward of the clean window alone, noisy block 0's a full forward of that block
alone, and changing clean block g changes only the noisy blocks after it). RoPE: a noisy row sits at its clean twin's
position (`Cfg.pos()`, the rope tables' rows taken at t mod L).

**Mixed training** (`Trainer(mixed=M, dmode="bd3", dlen, dblock, dbatch)`, the trainer's `mixed=M dlen= dblock=`):
every step t with t % M == 0 is a block-diffusion step, the others AR steps of the same weights. A diffusion step reads
dbatch = B T / (2 dlen) windows of dlen clean tokens (the trainer: the first half of its step's batch; dlen divides T),
doubles them, masks k ~ U{1..b} positions of every block with MASK_ID (7, `<|reserved_0|>` of the data/mix tokenizer:
no vocabulary change) and trains on those positions, weighted min(b / k, 8) (the per-block any-order bound; the cap
keeps the backward from saturating). Its draws are their own PRNG stream (seed + 3·2³², ctr = the step). Diffusion
steps skip the teacher (distillation is the AR steps' loss) and its cache, and run without image rows (a model with a
projector, as vlm3's: zeros, as text). `etrit=1` composes: E stays trits, and the MASK row
learns through the trit update. The full-window variant (`dmode="full"`, the experiment above) is in the spec only.

**Loss masks and images** (SFT / VLM data dirs: `train.mask.bin`, `train.img.bin`; `diff_eligible`, the driver's
`fill_elig`): a position of a diffusion window is *eligible* when its token is a trained target (mask byte 1) and not
an image placeholder (its `img.bin` row is -1: the diffusion steps have no image rows). Only eligible positions are
noised and scored; the others (system / user turns, markers, placeholders) stay clean in the noisy copy, as context.
A block of n eligible positions masks k = 1 + ((r n) >> 32) ~ U{1..n} of them (the k eligible of smallest (r, j);
an ineligible position ranks as r = 2³², after all of them), weighted min(n / k, 8); a block with n = 0 contributes no
loss. Without masks or images every position is eligible (n = b), which is the rule above, bit for bit. `vald` is then
the bound per eligible token (valid's mask and rows). The data must not use the MASK id elsewhere: data/pile-v5's
image placeholder is token 7, so it trains with `mask_id=8` (`<|reserved_1|>`).

At T 4096 and dlen 1024 a diffusion step is 2 windows of 2048 rows: the AR step's 4096 rows, so its context
(`HM.mask_ctx`) uses the AR context's buffers with another mask and RoPE rows; no memory is added. Its attention
(clean triangle, plus the noisy rows over the clean half and their own block; the kernels skip the tiles past a tile's
last key) is roughly 0.4x an AR step's at 4096 (expected, not measured).

**Evaluation**: `val` lines are the AR loss as before; with `mixed=` every checkpoint also logs `vald`, the
block-diffusion bound per token of the first `eval_tokens` of valid.bin (batches of dbatch windows of dlen, batch b
masked with ctr 2³¹ + b; the spec's `evaluate_diff`), and every 10 steps a `dtrain` line (the diffusion steps' mean
loss over their masked tokens, unweighted). `eval STATE mixed=1 dlen= dblock=` prints both.

## Files and checks

| part | file |
|---|---|
| spec: masks, stored and recomputed attention, `diffusion_batch`, `bd3_batch`, `diff_eligible`, `Trainer(mixed=...)`, `evaluate_diff` | `tern/intref_hybrid.py` |
| tensor code: `amask`, `mask_ctx`, `scale_rows`, `ktiles` | `examples/hybrid_int_model.tern` |
| gpu kernels: `allow` / `kend` in `softmax`, `attn_s`, `attn_v`, `attn_r`, `dsoft`; `row_scale` | `examples/hybrid_int_kernels.tern` |
| driver: `mixed=`, `bd3_batch`, `fill_elig`, `dstep`, `eval_diff`, logs, resume | `examples/hybrid_int_train.tern` |
| the d64 experiment | `scripts/research_diffusion/masked_diffusion.py` |
| tests | `tests/test_hybrid_bidir.py`, `tests/test_hybrid_bd3.py`, `tests/test_hybrid_mixed.py` |

Checked bit for bit against the spec: the recomputed attention == the stored one under every mask and chunk size; the
tensor code in the interpreter, the gpu kernels in the interpreter's simulation (stored and recomputed attention,
blocks across 32-row tiles, a trit E with a teacher, a model with a projector), the x86-64 compiled CPU path; train
stopped and resumed == not stopped; eval's bound == `evaluate_diff`. With loss masks and image placeholders (an
eligibility per position): `bd3_batch` never masks or scores an ineligible position, k covers 1..n, all-eligible ==
the unmasked rule bit for bit; the steps (elig.npy) in the interpreter, the kernels' simulation and the compiled
program (compiler.py, CPU and Metal) == the spec; train on a masked data dir with images stopped and resumed == not
stopped; eval's bound == `evaluate_diff(mask=, rows=)` (`tests/test_hybrid_mixed.py`, the masked tests). Written, not run yet (Apple Silicon): the compiled
program (ternc) on the CPU and on Metal (`tests/test_hybrid_mixed.py` `test_compiled_*`, skipped elsewhere), the
timings, the real fine-tune.

## Commands (the Mac)

The fine-tune of the trit-E model, AR at 4096 (YaRN over its 1024 window, recomputed attention) and block diffusion on
1024-token windows doubled to 2048, alternating:

```sh
B=./build/hybrid_int_train
$B train runs/tritE-mixed from=runs/tritE-int/kd/step_NNNNN etrit=1 data=data/mix \
    seq=4096 batch=1 attn=recompute rope=yarn yarn=4096 \
    mixed=2 dlen=1024 dblock=16 lr=268435 sched=wsd decay=0.2 tokens=20000000
$B eval runs/tritE-mixed/step_NNNNN data=data/mix mixed=2 dlen=1024 dblock=16    # AR loss and the diffusion bound
```

Kill criteria: the AR `val` more than ~0.02-0.03 nats above the parent's after the fine-tune (the d64 cost was 0.17);
the decoder timing above. Not built yet: the block-diffusion sampler in the decoder (`hybrid_int_gen`: a block's
noisy rows over the cache, unmasking by confidence) and self-speculative decoding.
