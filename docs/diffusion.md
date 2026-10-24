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
The two-level head (`head=two`, docs/integer_hybrid.md "Two-level head") composes: a diffusion step scores each masked
position as −log p(group) − log p(token | group) on the gathered head (the target group's token scores and the group
scores), and its weight multiplies both levels' dlogits (`scale_rows`; the spec's `_step` scales `dlg` and `dgl`);
`tests/test_head2_train.py` `test_mixed_*`.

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

**Doubled windows longer than seq** (2 dlen > T, e.g. the next pretraining's `seq=1024 dlen=1024`: 2 windows of 2048
rows per step of 4 x 1024). The rows still match the AR context's, but the stored attention doesn't: its GPU buffers
(the scores S, the probabilities, DPS, DS) hold N H T entries of the AR window, and a doubled window needs N H 2 dlen
of them. Before the fix the diffusion context used those buffers anyway, so the first diffusion step's `attn_s` /
`softmax` / `attn_v` wrote past them, over whatever buffers came next. The GPU then hung in some later kernel (the
sampled process was stuck in `rt_metal_wait` under `head2`): the kernels' division and square-root helpers (`udiv`,
`divq`, `isqrt64`: float estimates corrected by loops) loop for a very long time on garbage inputs, e.g. a zero or
negative divisor. The simulation reports it directly (`attn_s: index ... out of range for S`). Without `mixed=`, at seq
4096 with dlen 1024 (2 dlen <= T), and on the CPU path (its own probability tensors) nothing overflowed. A small model
at seq 1024 dlen 1024 overflowed too, but by luck nothing it overwrote made a kernel spin.

The fix (`HM.mask_ctx`): when 2 dlen > seq on the GPU with stored attention, the diffusion context recomputes its
attention instead (`attn=recompute`'s path, the same integers: `tests/test_hybrid_bd3.py`). It works in chunks of TC =
min(1024, seq) query rows (a multiple of 32), so its N H TC entries of scratch fit in the AR context's buffers. It gets
its own per-row m / Ss (MS), the dK^ limbs (KH, KL) and the chunk's probabilities (PCH): about 230 MB at d768, seq
1024, batch 4. Below seq 32 it gets scratch of its own. The trainer says so at the start ("their attention is
recomputed"), and `mask_ctx` panics if any context's attention scratch is still too small. The helpers are also bounded
now: `udiv` / `divq` take float estimates of the remainder's quotient until it is in range (exact for |a| < 2^62, b >
0, in at most ~6 rounds, capped at 16; 0 for b <= 0), and `isqrt64`'s correction loops are capped at 8. Results are
unchanged: the floor is unique, and the loops end before their caps inside the preconditions. Outside the
preconditions a bad value now stops the run with an error (`gpu kernel NAME: gpu_fail(CODE)`, docs/integer_hybrid.md
"No silent fallbacks") instead of hanging the GPU or giving a wrong number. Tests: `tests/test_head2_train.py`
`test_mixed_long_windows_*` (2 dlen = 2 seq at seq 8 and 32, with qlevels=4, YaRN, trit E and the two-level head; the
kernels' simulation failed with the out-of-range write before the fix), `tests/test_hybrid_int.py`
`test_int_helpers_simulated` (the helpers against exact floors / roots, and inputs outside their domain).

**Speed of the doubled windows** (`examples/hybrid_int_kernels.tern` `kgap_*`, `qgap_*`, `qfirst`, `qend`). Most of a
bd3 window's (i, j) are masked: a noisy row attends only the clean blocks before its own and its own noisy block, a
clean key only clean queries from it on and the noisy rows of later blocks, a noisy key only its own block's rows. The
kernels used to skip only the tiles past a row tile's last key, so a diffusion step computed the noisy rows against the
whole clean half and, in the dK / dV sums (`attn_r` modes 2 and 3), every key against every query of its chunk (4x
the needed work). Now each kernel skips the ranges no allowed (i, j) falls in: `attn_s` whole 32 x 32 tiles, `attn_v` /
`attn_r` 32-wide slices (the noisy rows' gap of clean keys; for keys, the query range from `qfirst` to `qend` and the
noisy rows before the block after a clean key's), `softmax` / `dsoft` the per-row gap (each lane's index past it by a
multiple of 32). The skipped terms were 0 or never read, so the integers are the same (block-causal masks, `mk` 2, get
the tighter query range too). Tests: `tests/test_hybrid_mixed.py` `test_*_gpu_kernels_*` / `test_compiled_*` at T 128,
dlen 64, blocks of 16 (whole tiles and slices skipped), with the stored and the recomputed attention, besides the
earlier shapes; and the trainer at the next pretraining's options (d768, 2 layers, 3^11 two-level head, trit E,
qlevels=4, YaRN, mixed=2 dlen=1024 dblock=16; 40 steps): the same log and checkpoint byte for byte as before.

Measured there (d768, 2 layers, batch 4 x 1024, on the GPU shared with a 12-layer training run, so the times are noisy
and inflated; GPU busy ms per step, min / median over 22 steps of `TERN_METAL_LOG=1`): diffusion steps (mixed=1,
dlen=1024) 251 / 356 before, 198 / 281 after; per-kernel `attn_r` (the dK / dV sums) 10.5 → 6.9 ms per launch, the
diffusion steps' attention in all ~36% less. Wall time of mixed=2 steps 10 → 40, 3 interleaved runs each: 26.5 / 28.7 /
25.0 s before, 22.6 / 15.3 / 19.3 s after (with the trainer's other changes, docs/integer_hybrid.md "Trit E on the
gathered head").

With local / global attention (docs/integer_hybrid.md "Local / global attention") the bd3 gaps are the second of two
per row and tile. The first holds a local head's clean keys below its window, so a noisy row of a local head skips
them too. The grids over key tiles are sized for every head to the clean keys and the own block's (about half the
doubled window, `HM.kgrid`), with each threadgroup looping over the tiles its row tile has beyond that. These are the
same integers (`tests/test_hybrid_window.py` `test_compiled_grids`, with windows and without); the diffusion step's
speed with them is not measured.

**dattn=stored** (an option; the default `dattn=recompute` keeps the chunks above): the stored-attention buffers sized
for the doubled windows (`HM.set_attn_rows(2 dlen)`: S, DPS, DS and every layer's probabilities hold N H 2 dlen
entries, read flat by the GPU path), so the diffusion steps keep their attention stored (the same integers; tests:
`test_mixed_long_windows_*` with both). It doubles the attention's memory (12 layers, seq 1024, batch 4: 4.5 GB
instead of 2.3 GB) and was no faster: at V 32768 (memory to spare) mixed=2 steps took 16.6 / 16.2 s per 30 stored
against 16.1 / 16.9 recomputed, and at 3^11 beside the 12-layer run (memory pressure) it was 30-50% slower.

**dlen=512 instead of 1024** at seq 1024: the doubled windows are 1024 rows, which fit the AR buffers (the stored path,
no recomputation, no memory added), and the attention per step halves (4 windows of 512² clean-triangle + noisy-block
pairs instead of 2 of 1024²). GPU busy per diffusion step (same setup, min / median): 151 / 162 ms at dlen 512 against
198 / 281 at dlen 1024 (before this change: 162 / 296 and 251 / 356). It trains the noisy blocks with half the clean
context (512 tokens): a modeling choice, not a speed-only one.

**Evaluation**: `val` lines are the AR loss as before; with `mixed=` every checkpoint also logs `vald`, the
block-diffusion bound per token of the first `eval_tokens` of valid.bin (batches of dbatch windows of dlen, batch b
masked with ctr 2³¹ + b; the spec's `evaluate_diff`), and every 10 steps a `dtrain` line (the diffusion steps' mean
loss over their masked tokens, unweighted). `eval STATE mixed=1 dlen= dblock=` prints both.

## The sampler

`examples/hybrid_int_gen.tern diffusion=1` (`examples/hybrid_int_decode.tern` `diffuse`, `block_logits`,
`sample_conf`; spec `tern/intref_hybrid_decode.py` `generate_diffusion`, `Decoder.block_logits`, `sample_conf`):

```sh
B=./build/hybrid_int_gen
$B runs/tritE-mixed/step_NNNNN tokenizer=data/mix/tokenizer.json text="..." n=256 \
    diffusion=1 dblock=16 dsteps=4 mask_id=8 temp=0.8 topk=40 seed=1      # 16-token blocks in 4 steps
```

- **The MASK id** is the run's: `hybrid_int_train mixed=` writes `RUN/diffusion.npy` = [mask_id, dblock, dlen,
  mixed] (every session with mixed=; a session without keeps the file), and the decoder reads its mask_id (next to
  the checkpoint or in its run dir). Another `mask_id=` stops with an error ("the checkpoint's run was trained with
  mask id 8 ..."), and so does a train / eval session on a run that has the file. A wrong MASK id does not fail on its
  own: the model reads the wrong token as noise, and the blocks come out as garbage. A run older than the file
  (runs/next6, trained with `mask_id=8`) takes `mask_id=` (default 7, with a note that it was assumed): pass
  `mask_id=8` for next6. Tests: `tests/test_hybrid_speculative.py` `test_mask_id_from_the_run`,
  `test_trainer_keeps_diffusion_settings`.

- **Blocks** are aligned to multiples of `dblock` from position 0, as in training (a window's blocks start at its
  position 0). The block holding the prompt's end starts at g0 = P - P mod dblock; the prompt's tail g0 .. P - 1 sits
  in it as known tokens (a noisy block with those positions unmasked), the rest is `mask_id`.
- **The cache** holds the clean rows of positions < g0: the prompt's head, then every finished block. They are
  ordinary causal rows, so they are exactly the bd3 window's clean copy (a clean row never reads a noisy one).
- **A denoising step** runs the block's rows over the cache (`block_logits`): every row attends to the whole cache
  and the whole block, its own position included, bidirectionally; RoPE at the absolute positions g0 + j, which is
  the training convention (a noisy row sits at its clean twin's position, `Cfg.pos()`). Its K / V go into the cache
  slots g0 .. g0 + dblock - 1 for the step's attention only. A step draws a token and a confidence at every
  still-masked position and unmasks the k = ceil(left / steps left) most confident; `dsteps` steps per block
  (default `dblock`: one token per step; `dsteps=1`: all at once).
- **Then** the finished block is fed as clean causal rows (the AR decoder's `feed`, so its batched prefill on the GPU),
  overwriting the noisy rows' cache slots, and the next block starts. A block costs dsteps block passes plus one
  clean pass of dblock rows (the clean re-encode is BD3-LM's; the last block skips it).
- **The draw** (`sample_conf`, integers only): `mask_id`'s logit is set below every int32 logit (MASK is never
  generated), then the AR sampler (`temp` in Q16, `topk`, `seed`; greedy at temp=0) draws with the PRNG's counter =
  the position and its element s R + r (step s, row r). The confidence is the drawn token's probability under the
  sampler's integer weights, floor(w_y 2^30 / S) (Q30): the top-k weights at temperature `temp`, and for greedy the
  argmax's weight at temperature 1 over the whole vocabulary. Ties go to the lower position.
- **A two-level head** (cfg NG > 0; `sample_conf2`, spec `intref_hybrid_decode.sample_conf2`): the block step
  computes the group scores of its rows too (`block_gl`); `mask_id`'s token score goes below every int32 logit (and its
  group's score, if it is the group's only token); the group is drawn by the sampler on the group scores (PRNG element
  s R + r), then the token by the sampler on its group's scores (element dsteps R + s R + r: so dsteps 1 uses the AR
  two-level sampler's elements r and R + r); the confidence is the product of the two levels' (rshr(cg ct, 30), Q30).
  Greedy: the certified argmax of the full distribution and its p. `tests/test_hybrid_diffusion_decode.py`
  `test_two_level_*`: the spec over the cache == over the bd3 training window, the tern decoder == the spec
  (interpreter CPU and simulated GPU, compiled CPU and Metal).
- **Ends**: n tokens per row, the context (only positions below `tmax`: the last block is cut to `tmax`, and an AR
  run would draw one more token, from the last position), or stop ids: a row ends at its first stop id (the rest of
  that block is filled but dropped); generation ends when every row has stopped (`stream=1`: when row 0 has, as the
  AR stream; its `t <id>` lines come a block at a time).
- **dblock=1 is not AR decoding.** A block of one position predicts position p from the row at p with MASK as input
  (the diffusion mode's prediction), the AR decoder from the row at p - 1 with the previous token: different
  functions of the same weights. What does hold (the first two tested): a one-position block is one decoder step on the MASK
  token (the bidirectional bound of one row is the causal one); the cache after a block equals the AR prefill of the
  same tokens; dblock=1 dsteps=1 draws with the AR sampler's PRNG element at that position.
- Positions past the diffusion training window `dlen` (1024 for the trit-E fine-tune) were seen by the AR steps
  only: blocks beyond 1024 run, but the diffusion mode was not trained there.
- On the GPU the block runs through the batched prefill's kernels (`pf_rows`: the trainer's GEMMs and the pf_*
  attention) with the bound `bd = 1` (`hybrid_int_kernels.tern` `pf_last`: every query's keys are j <= g0 + C - 1, not
  j <= its own position), then the head on all the block's rows; `diffusion=1` makes the decoder keep the cache as
  words and the prefill chunk at least `dblock` (also at 33 rows and more, where it otherwise would not). The
  sampling of the block's positions is on the CPU (the logits read back per step).

Checks (`tests/test_hybrid_diffusion_decode.py`, a d32 model trained 4 steps with mixed=2 and MASK id 8, KVQ 4 and
1): the spec equals an independent generator on the bd3 training window (`Trainer.forward` of the doubled window per
step, no cache) token for token, greedy and sampled, dsteps = dblock, 1 and between, blocks of 1, 4, 8 with the
prompt's tail inside a block; the tern decoder equals the spec in the interpreter (tensor code, and the gpu kernels'
simulation: pf_sc, pf_scm, pf_sct with two-trit queries, the recomputed pf_rcs / pf_rcv), with rows, stop ids, the
stream protocol, a one-token prompt, tmax inside a block.

**To run on the Mac** (not run here: no Metal, and the machine's GPU was busy):

```sh
uv run pytest -q tests/test_hybrid_diffusion_decode.py          # test_compiled: the compiled CPU path and Metal
uv run pytest -q tests/test_hybrid_decode.py tests/test_hybrid_long.py tests/test_hybrid_decode_trit_e.py \
    tests/test_hybrid_sparse.py tests/test_hybrid_codeq.py         # the pf_* kernels' new bd argument (causal: bd 0)
uv run python -m tern.compiler examples/hybrid_int_gen.tern -o build/hybrid_int_gen
for s in 16 8 4 2 1; do                                           # tokens/s vs dsteps (and AR below) on the trit-E model
  $B runs/tritE-mixed/step_NNNNN tokenizer=data/mix/tokenizer.json text="Once upon a time" n=256 temp=0 stop=-1 \
      diffusion=1 dblock=16 dsteps=$s mask_id=8 | tail -1
done
$B runs/tritE-mixed/step_NNNNN tokenizer=data/mix/tokenizer.json text="Once upon a time" n=256 temp=0 stop=-1 | tail -1
for b in 1 4 8 16; do                                             # the kill criterion: one block pass of b rows
  $B runs/tritE-mixed/step_NNNNN tokenizer=data/mix/tokenizer.json text="Once upon a time" n=256 temp=0 stop=-1 \
      diffusion=1 dblock=$b dsteps=$b mask_id=8 | tail -1         # ms / block steps ~ one pass (+ the clean feed)
done
```

The summary line gives the block steps and the milliseconds, so ms per step and tokens/s against AR's line.
Self-speculative decoding and remasking: "Generation on next6" below.

## Generation on next6

runs/next6 was trained with next-token and block-diffusion steps together (`mixed=2 dlen=1024 dblock=16 mask_id=8`,
3^11 two-level head, qlevels=4, YaRN, trit E). Here are two ways to have its diffusion mode draft for its AR mode.
They were measured at **step_269824** (the 85% checkpoint).

**Self-speculative decoding** (`hybrid_int_gen spec=1 dblock=k dsteps=d`; `Dec.speculate`). It works on one row, in
rounds. A round at position p starts from the AR logits of p, which the last causal row already holds:

1. The AR sampler draws token a at p.
2. The diffusion mode fills a block of k positions, p .. p + k - 1: a is known at p, MASK is at the others. It takes
   d block passes (`fill`, diffuse's confidence order). The block is not aligned to multiples of 16: with RoPE, a block
   shows its place only relative to its clean context. The prompt's tail is not re-encoded.
3. One causal pass runs over the k tokens. These are the batched prefill's rows, with the head on every row
   (`pass_rows`).
4. Draft i is kept while it equals the AR sampler's token from row i - 1. The first mismatch ends the round. The row
   of the last kept token gives the next round's logits. The cache past it is stale, and the next round overwrites it
   before reading it.

The acceptance test is "the draft equals what the AR loop would draw at this position". The AR sampler is
counter-based (PRNG counter = the position, element = the row), so the output is the AR decoder's **token for token,
at any temperature**, with the same seed and stop ids. That is stronger than the standard speculative-sampling rule:
accept with probability min(1, p/q), else resample from (p - q)+. That rule preserves only the distribution, and with
the integer sampler it would need p and q as exact rationals of the Q20 weights. To make drafts agree more often, they
use the AR draw's own random number at their position (`fill` passes PRNG element 0, and for the two-level draw
elements 0 and 1, which are sample2's). This is a coupling of the draft with the AR draw; it does not affect
exactness.

On the GPU the passes run with a **lazy two-level head**: the pass stops at the final residuals, and the CPU computes
the final norm (HM.inorm, norm_fwd's integers) and the 243 group scores. A group's 729 token scores are computed only
when the certified greedy search or the sampler opens that group (`hscores`), as dn_head2 does for the AR steps.
Without it, a pass also ran the 177147 x 768 head GEMM on every row. The integers are the same.

**Remasking** (`remask=R rthr=T rsteps=s`; `Dec.remask`). It is approximate. The block is filled as above, then up to
R rounds follow: the causal pass scores every draft by its AR log-probability given the block's tokens before it;
drafts below -T nats are re-masked and filled again in s block passes; the block is then kept as it is. The last
causal pass is its clean rows.

**Exactness.** Greedy and at temp 0.7 / top-k 40 (seed 1), speculative decoding gave the AR decoder's 96 tokens, bit
for bit, on all 16 prompts and at every setting: k = 16 and 8, d = 1, 2, 4. The tests (`tests/test_hybrid_speculative.py`)
check the same on the tiny mixed=2 models of `test_hybrid_diffusion_decode.py`, in these settings:

- devices: the interpreter's tensor code, the gpu kernels' simulation, compiled on the CPU and on Metal;
- heads: one-level and two-level (the lazy head on Metal);
- runs: greedy and sampled, k = 1, 3, 4, 8, stop ids, the context's end;
- an oracle's drafts: the AR output itself, and the AR output with every third token changed. The diffusion drafts of
  random tiny models are never accepted, so the oracle makes the acceptance and the rollback paths run.

**Setup.** The evaluation used 16 prompts: 4 English prose, 3 Wikipedia-style facts, 3 code, 3 math, and 3 chat in
the chat template of `ternary/tokens.py`. Each run generated 96 new tokens with stop=-1 and seed 1. Every continuation
was judged by next6's own AR NLL of the generated tokens given the prompt (`judge=1`: score= on prompt + tokens) and
by its 4-gram repetition (the fraction of its 4-grams seen earlier in it). The sweep is
`scripts/research_diffusion/next6_gen.py`, one decoder process at a time under `TERN_THREADS=2 nice`.

**Timing caveat.** The GPU was shared with next6's training the whole time. Wall times varied up to ~40x for the same
work: greedy AR took 4.6 to 177 ms per token across the 16 prompts, which cost about the same. So the absolute numbers mean little, and
the ratios and the forward passes per token carry the result. Passes are counted after the prompt's prefill: AR is one
per token; diffusion counts its block passes plus one clean feed per finished block; speculative counts d + 1 per
round.

| method | judge NLL | 4-gram rep | passes / token | ms / token, median (min) | AR's / this, median | tokens = AR's |
|---|---|---|---|---|---|---|
| AR greedy | **0.556** | 0.605 | 0.99 | 15.7 (4.6) | 1.00x | — |
| AR temp 0.7, top-k 40 | 1.662 | **0.075** | 0.99 | 15.9 (11.6) | 0.99x | — |
| diffusion, 16 per block in 1 step | 1.073 | 0.880 | 0.13 | 9.4 (7.1) | 1.68x | 0/16 |
| diffusion, 2 steps | 1.577 | 0.708 | 0.21 | 12.8 (11.3) | 1.23x | 0/16 |
| diffusion, 4 steps | 1.944 | 0.469 | 0.34 | 19.9 (15.7) | 0.79x | 0/16 |
| diffusion, 8 steps | 1.325 | 0.529 | 0.59 | 32.6 (25.7) | 0.48x | 0/16 |
| diffusion, 16 steps | 0.734 | 0.580 | 1.06 | 59.2 (52.3) | 0.27x | 1/16 |
| speculative k 16, d 1 | 0.556 | 0.605 | **0.61** | 32.2 (18.3) | 0.49x | **16/16** |
| speculative k 16, d 2 | 0.556 | 0.605 | 0.87 | 44.4 (19.4) | 0.35x | 16/16 |
| speculative k 16, d 4 | 0.556 | 0.605 | 1.21 | 57.0 (21.1) | 0.28x | 16/16 |
| speculative k 8, d 1 | 0.556 | 0.605 | 0.62 | 28.8 (18.1) | 0.55x | 16/16 |
| speculative k 8, d 2 | 0.556 | 0.605 | 0.83 | 37.8 (22.8) | 0.42x | 16/16 |
| speculative k 8, d 4 | 0.556 | 0.605 | 1.14 | 51.4 (31.7) | 0.31x | 16/16 |
| speculative k 16, d 2, temp 0.7 | 1.662 | 0.075 | 1.54 | 74.9 (46.2) | 0.21x | 16/16 (= AR temp 0.7) |
| remask d 2, 1 round, < -4 nats | 1.865 | 0.443 | 0.33 | 17.5 (12.9) | 0.90x | 0/16 |
| remask d 2, 2 rounds, < -4 | 1.843 | 0.274 | 0.54 | 27.6 (18.9) | 0.57x | 0/16 |
| remask d 2, 2 rounds, < -2 | 1.585 | 0.412 | 0.55 | 27.5 (24.5) | 0.57x | 0/16 |
| remask d 4, 1 round, < -4 | 1.778 | 0.336 | 0.55 | 28.3 (17.4) | 0.56x | 0/16 |
| remask d 4, 2 rounds, < -2 | 1.428 | 0.356 | 0.82 | 65.4 (30.8) | 0.24x | 0/16 |
| remask d 2, 4 rounds, < -2 | 1.417 | 0.401 | 0.89 | 73.1 (49.2) | 0.22x | 0/16 |

The judge loss rewards repetition. Greedy AR loops ("is the most important city in the world. The city is the most
important city in the world, ..."), and its 0.556 is the floor by construction: greedy picks the judge's own argmax.
Diffusion at 1 step scores 1.07 only because 88% of its 4-grams repeat. So read the judge NLL together with the
repetition column, and compare a method only with others of similar repetition.

**Acceptance** (speculative, greedy; drafts accepted per round, i.e. tokens per round minus 1):

| setting | rounds | tokens / round | accepted drafts: mean | rounds accepting 0, 1, 2, ... k - 1 drafts |
|---|---|---|---|---|
| k 16, d 1 | 469 | 3.28 | 2.27 | 47 154 91 82 45 33 10 1 2 1 0 0 0 0 0 3 |
| k 16, d 2 | 445 | 3.45 | 2.45 | 46 149 92 59 41 24 10 5 8 3 0 2 1 0 0 5 |
| k 16, d 4 | 373 | 4.12 | 3.12 | 48 120 76 37 21 17 2 9 3 5 5 3 4 4 2 17 |
| k 8, d 1 | 473 | 3.25 | 2.24 | 44 153 97 84 46 28 11 10 |
| k 8, d 2 | 423 | 3.63 | 2.63 | 46 127 90 59 20 5 9 67 |
| k 8, d 4 | 354 | 4.34 | 3.34 | 50 96 32 33 16 12 6 109 |
| k 16, d 2, temp 0.7 | 789 | 1.95 | 0.94 | 342 276 100 39 20 8 2 2 0 0 0 0 0 0 0 0 |

What these show:

- Typically 1-3 drafts are accepted. Whole blocks are accepted only when the AR output loops: the 17 rounds at k 16,
  d 4 that took all 15 drafts. At k 8 a fully accepted block of 7 is common (67 and 109 rounds) because a short block
  fits inside one AR phrase.
- Sampled at 0.7, the coupled drafts match about one token per round.
- More denoising steps buy more accepted tokens, but less than they cost: from d 1 to d 4, tokens per round go from
  3.3 to 4.1 while passes per round go from 2 to 5.

**The speed.** An interleaved benchmark took 3 rounds x 4 prompts per method, alternating methods within each round so
that each saw the same load (`--bench 3`, no judge). Its median ms per token: AR 24.4, speculative k 16 d 1 50.4, k 8
d 1 47.9, k 16 d 4 94.0, diffusion 1 / 4 / 16 steps 13.2 / 31.9 / 103.1. As ratios, AR / speculative is 0.48x
median and 0.62x best. A pass of 8 or 16 rows through the batched prefill's kernels (`pass_rows`) cost 70-95 ms, but
an AR step cost 21-24 ms: one block pass is ~3.3-4 AR steps. It costs about that even for 1 row: diffusion blocks of 1
take ~70 ms per pass. So it is the path's fixed cost (169 kernels in 20 command buffers, each behind the trainer's
work), not the rows. The AR decoder runs 16 steps per GPU batch with the sampler on the GPU (`steps_sampled`).
Speculative decoding needs d + 1 such passes per round (2 at d 1) for 3.3 tokens, about 0.6 passes per token. Each
pass costs ~3.5 AR steps, so it would break even at ~7 tokens per round, twice the measured acceptance.

**Recommendation.**

- **Speculative decoding: not a speedup on next6 as it is.** It is exact, and it needs only 0.61 forward passes per
  token at k 16 / 8, d 1 (a 1.6x cut in passes). But an accepted draft run averages 2.3 tokens, and a 16-row pass
  costs several AR steps here, so wall time is ~2x AR's.
- **Settings to keep:** d = 1 and k = 8 (the cheapest pass, the same acceptance as 16).
- **What would change the verdict** (it needs both, or a much better drafter):
  - a few-row causal pass that costs ~1-1.5 AR steps (a matrix-vector kernel path for 8-16 rows of one sequence,
    instead of the trainer's GEMM tiles; the measured ratio would be worth re-taking on an idle GPU);
  - acceptance near 6 tokens per round. A drafter trained or distilled toward the AR mode's greedy choices is the
    usual route.
  - Another option is to merge the verify pass of one round with the draft pass of the next (one pass of 2k rows
    under a bd3-style mask, drafting as if every draft were accepted). That halves the passes when drafts are
    accepted.
- **Remasking: not worth it.** Compared with plain diffusion at equal passes, it does lower the repetition: 0.27-0.44
  against 0.47-0.71 at 0.33-0.55 passes per token. But its judge NLL stays at 1.4-1.9, and its text keeps diffusion's
  stutters. Example: "in the city,,, France, and the city, in the middle of the city. The largest the center of the
  city of the city, the city of Paris, ..." The reason is that a re-masked greedy position is often filled with the
  same token again, since its neighbours barely changed.
- **Plain diffusion:**
  - 1-2 steps per block are faster than AR (1.7x / 1.2x), but they produce repetition and "of of of" soup;
  - 16 steps are coherent but loop and cost 4x AR;
  - for this model, AR (or speculative decoding, when exactness matters and the pass cost falls) is the generator.

Samples (prompt "Paris is the capital and most populous city of France. It is located", 96 tokens; judge NLL in
brackets):

- AR greedy [0.62], also every speculative setting: " in the heart of the city, and is the most important city in
  the world. The city is the most important city in the world, and is the most important city in the world. ..."
- AR temp 0.7 [2.18]: " on the west bank of the Numeaux road, in the northern portion of the city, the northern end of the
  town and the northern tip of the town. The city was founded by the French government in 1865 ..."
- diffusion 2 steps [2.10]: " on the side of of of France, and is the the part of of of the city.. The part of of the is
  of one of of of the is of of of of of ..."
- diffusion 16 steps [1.14]: " on the border of the city and the border of the city. The city is located on the border of
  the city and the border of the city. ... History The city was found..."
- remask d 4, 2 rounds, < -2 [1.31]: " in the northern city, and is in the south, between France, and the French Empire. It
  is the capital of both the French, and the capital of the French. ..."

Chat ("What are three tips for staying focused while studying?"):

- AR greedy [0.85]: "When studying, focus is essential to stay focused and focused. Here are some tips to help you stay
  focused and focused: 1. **Read and understand your goals**: ..."
- diffusion 4 steps [4.50]: "Having a study and study can can can can be a frustrating and effective task. Here can help
  some tips to help you and and your you to to avoid ..."
- diffusion 16 steps [1.22]: "Having a staying focused while studying can can be a rewarding and rewarding experience. Here
  are three tips to help you stay focused while studying: 1. **Clear focus and focus**: ..."
- remask d 2, 2 rounds, < -2 [1.91]: "When studying and while studying regularly, it's also essential to focus on your
  goals and goals. Here are some tips to on your goals, goals, and goals: ..."

To run (the checkpoint's run has no diffusion.npy, so mask_id=8; `--table FILE` / `--bench-table FILE` print the
tables):

```sh
uv run python -m tern.compiler examples/hybrid_int_gen.tern -o $SCRATCH/hybrid_int_gen
uv run python scripts/research_diffusion/next6_gen.py --bin $SCRATCH/hybrid_int_gen \
    --ckpt runs/next6/step_269824 --out $SCRATCH/gen.jsonl --methods ar,spec1,spec1_k8,diff4,remask2_r2_t2
$SCRATCH/hybrid_int_gen runs/next6/step_269824 tokenizer=runs/next6/tokenizer.json text="..." n=96 temp=0 \
    spec=1 dblock=8 dsteps=1 mask_id=8 judge=1          # the metrics line: passes, rounds, acc=, nll=, rep4=
```

## Files and checks

| part | file |
|---|---|
| spec: masks, stored and recomputed attention, `diffusion_batch`, `bd3_batch`, `diff_eligible`, `Trainer(mixed=...)`, `evaluate_diff` | `tern/intref_hybrid.py` |
| tensor code: `amask`, `mask_ctx`, `scale_rows`, `ktiles` | `examples/hybrid_int_model.tern` |
| gpu kernels: `allow` / `kend` in `softmax`, `attn_s`, `attn_v`, `attn_r`, `dsoft`; `row_scale` | `examples/hybrid_int_kernels.tern` |
| driver: `mixed=`, `bd3_batch`, `fill_elig`, `dstep`, `eval_diff`, logs, resume | `examples/hybrid_int_train.tern` |
| the d64 experiment | `scripts/research_diffusion/masked_diffusion.py` |
| tests | `tests/test_hybrid_bidir.py`, `tests/test_hybrid_bd3.py`, `tests/test_hybrid_mixed.py` |
| sampler: `generate_diffusion`, `Decoder.block_logits`, `sample_conf` (spec); `diffuse`, `block_logits`, `cpu_block`, `gpu_block` (tern); `pf_last` / `bd` in the pf_* kernels | `tern/intref_hybrid_decode.py`, `examples/hybrid_int_decode.tern`, `examples/hybrid_int_gen.tern` (`diffusion=1`), `examples/hybrid_int_kernels.tern` |
| sampler tests | `tests/test_hybrid_diffusion_decode.py` |
| self-speculative decoding, remasking: `speculate`, `remask`, `pass_rows` (causal or block rows, the lazy two-level head), `fill`; `spec=1`, `remask=`, `judge=1` | `examples/hybrid_int_decode.tern`, `examples/hybrid_int_gen.tern` |
| their tests (== AR token for token; the MASK id of `RUN/diffusion.npy`) | `tests/test_hybrid_speculative.py` |
| the next6 sweep | `scripts/research_diffusion/next6_gen.py` |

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
the decoder timing above. Generation in diffusion mode: "The sampler" above (`hybrid_int_gen diffusion=1`);
self-speculative decoding and remasking: "Generation on next6" (`spec=1`, `remask=R`).
