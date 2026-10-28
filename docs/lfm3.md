# LFM3's architecture changes, measured for the integer hybrid

Liquid AI's LFM3 (2026-10, LiquidAI/LFM3-1.7B on Hugging Face) is a 24-layer tri-hybrid: 13 gated short convolutions
(width 7), 5 sliding-window attention layers (window 256, full RoPE, base 10^4) and 6 global attention layers (partial
RoPE: the highest-frequency half of each head rotated, base 10^6), GQA 16/4, QK-norm, a per-head sigmoid output gate,
sandwich norm, a 128K vocabulary and a 256K context. This page is what we measured of each change for our model, what
was built, and what it suggests for the next pretraining ([next_pretraining.md](next_pretraining.md) "LFM3's per-head
gate and global-head positions" has the A/B to run on the Mac).

| what | files |
|---|---|
| float proxy: conv / sliding / global layers with LFM3's options, trained short, evaluated to 32x | `lfm3/lm.py` (`--ckpt` resumable), `lfm3/run.sh`, `lfm3/jobs*.txt`, results `lfm3/results/*.txt` |
| the copy probe inside the trained length (control) | `lfm3/copycheck.py` |
| privileged-basis test of conv channels | `lfm3/privileged.py` |
| book data for long windows (one Gutenberg shard, 4096-token BPE) | `lfm3/prep_data.py` -> `data/lfm3_books` |
| an integer checkpoint at up to 262144 tokens: loss by position, passkey, the Q15 rounding | `scripts/research/ctx256k.py` |
| per-head attention-sink mass and output size | `scripts/research/sinkmass.py` |
| integer vs libm RoPE tables | `scripts/research/ropeint_diff.py` |
| built: `pbits=`, integer RoPE tables (default), YaRN past L | [integer_hybrid.md](integer_hybrid.md) "Long contexts", "Integer RoPE tables"; `tests/test_longctx.py` |
| built: `rope_glob=full\|partial\|none`, `gate=1` | [integer_hybrid.md](integer_hybrid.md) "LFM3's options"; `tests/test_lfm3_arch.py` |

## The float proxy (`lfm3/lm.py`)

A small JAX book LM (d128, 8 layers, 4 heads, 2.0M parameters, SwiGLU, tied embedding) on `data/lfm3_books`, trained
at 256 tokens for 1200 steps of 16 (4.9M tokens), evaluated at 8192 (32x: the stretch from an 8k-trained model to
256K). Layer kinds `glob` / `swa` (window 64, + `--sinks`) / `conv` (LFM2/3's `C * conv_7(B * x)`), with `--gate`,
`--qknorm`, `--sandwich`, `--grope full|partial|none`. One seed per arm; CPU float, so a rerun on another host differs
by ~0.01 (round 2's rerun of round A: every arm within 0.015, same ordering).

**Round 1** (no copy training, no sinks; `lfm3/results/{base,ours_next,lfm3,lfm3_fullrope}.txt`), loss at positions
0-128 -> 4k-8k of 8192:

| layout | val at 256 | plain RoPE | YaRN on the global layers |
|---|---:|---|---|
| 8 global layers (our model before local heads) | 4.498 | 4.45 -> 5.48 | 4.79 -> 5.02 |
| next6's kind: 5 local + 3 global | 4.492 | 4.46 -> 4.60 | 4.58 -> 4.59 |
| LFM3's: 4 conv, 2 local, 2 global, gate, QK-norm, sandwich, partial RoPE 10^6 | 4.548 | 4.50 -> 4.52 | 4.54 -> 4.52 |
| the same, full RoPE | 4.546 | 4.53 -> 4.53 | 4.58 -> 4.53 |

**Round 2** (`lfm3/jobs2.txt`: 50 % of training windows hold a repeated 32-token passage, sinks 1;
`lfm3/results/c_*.txt`), next6's kind of layout (5 local + 3 global) unless noted:

| arm | val at 256 | 0-128 -> 4k-8k, plain | YaRN | all 8192, plain |
|---|---:|---|---|---:|
| full RoPE (ours) | 4.522 | 4.51 -> 4.68 | 4.56 -> 4.53 | 4.652 |
| partial RoPE, 10^6 | 4.542 | 4.49 -> 4.65 | 4.54 -> 4.56 | 4.633 |
| no RoPE on the global layers | 4.526 | 4.48 -> **4.46** | - | 4.463 |
| full RoPE + per-head gate | 4.484 | 4.44 -> 4.52 | 4.47 -> 4.49 | 4.503 |
| conv layout (4 conv, 2 local, 2 global), full RoPE | 4.438 | 4.43 -> 4.40 | 4.44 -> 4.42 | **4.390** |
| conv layout, partial RoPE | **4.429** | 4.35 -> 4.40 | 4.40 -> 4.41 | 4.404 |

- The gate wins at the trained length in both runs (-0.04) and stays ahead at 32x.
- Global-head positions: none, partial and full tie at the trained length; only no RoPE stays flat to 32x without
  tables; partial RoPE behaved like full RoPE here.
- Conv layers: best of round 2 at both lengths, but worse than attention in round 1 (other training: no repeated
  passages, no sinks). Not settled.
- **Retrieval is not measured by the proxy.** `lfm3/copycheck.py` shows the round-2 models do not copy even inside
  their 256 tokens (a repeat 8-190 tokens later is <= 0.06 nats easier), so the long copy probe in the logs means
  nothing. Random-token repeats (`--copy-random`) and 4000 steps of a d64 model did not teach copying either; a
  one-layer fixed-offset copy task does learn (5.5 -> 4.1 nats in 600 steps), so the attention is correct and copying
  is slow to appear at this size and init. Retrieval is measured on the integer model instead (below).
- Conv channels are a privileged basis (`lfm3/privileged.py`, 32 x 256 held-out tokens): their activations' excess
  kurtosis is 24-40 (mean; median 16-25) against 1.5-3 for random orthonormal directions of the same space; attention
  head-output coordinates 1.4-11 vs 0.4-4. Token selectivity (the top 1 %'s share on one token type) is mixed: above
  random in conv layers 0-1 (0.14 vs 0.10, 0.19 vs 0.15), below in 3 and 5 (0.22 vs 0.51, 0.20 vs 0.27).

## next6-l8 at long contexts (`scripts/research/ctx256k.py`)

The integer checkpoint next6-l8 (step 03973; 12 layers d768, 36 global + 60 local heads with window 512, trained to
8192 with YaRN-8192 tables), its exact forward on the CPU, one book (*The Outline of History*, Gutenberg 45368; the
shard may overlap pretraining), a pass key in the long-context training's recall format at depth 10 / 50 / 90 %:

| T | tables | pass key (distance back) | loss 4k-8k | loss 8k-16k | global heads: mass lost to rounding | output rel. error |
|---:|---|---|---:|---:|---:|---:|
| 2048 | own (8192) | 3/3 (245-1633) | - | - | 0.13 % | 0.20 % |
| 8192 | own | 3/3 (808-7365) | 3.01 | - | 1.1 % | 1.6 % |
| 16384 | own | 0/3 (even 1633) | 3.01 | 3.99 | 2.1 % | 3.6 % |
| 16384 | YaRN 16384 | 2/3 (14731 yes, 8210 no, 1633 yes) | 3.02 | 3.91 | 2.1 % | 3.8 % |

- Past its tables' length the model breaks everywhere (the global heads' untrained distances), not just at long
  distances; YaRN to the window keeps retrieval at 2x. Hence the default "YaRN to the context past L".
- The Q15 probabilities lose mass in proportion to the context (rows of spread attention round to 0): extrapolated,
  tens of percent at 256K. Hence `pbits=` for the global heads when decoding long (exact, integer; the rounding error
  shrinks by 2^(N-15), `tests/test_longctx.py`).
- Cost: ~60 s per 8K window, ~3 min per 16K on 4 cores; quadratic in the global heads.
- On the GPU: `scripts/research/ctx256k_gpu.py CKPT T [yarn=L] [pbits=N|auto]` (the same windows and JSON fields;
  the forward is `hybrid_int_gen scan=`, examples/hybrid_int_decode.tern `scan`: the batched prefill's chunks with
  the recomputed attention, the trainer's gathered two-level loss after each chunk, the rounding statistics by the
  kernel `pf_stat` on the last 1024 rows). It equals the CPU script exactly: the per-position losses bit for bit at
  2048, and at 32768 (YaRN 32768) every bucket, pass key and rounding number of the CPU's JSON, the 36 heads' stats
  to 1e-8. 27.6 s per 32K window (the CPU: 192 s), 2.2 GB peak.

- At 262144 (YaRN 262144 over 1024, `pbits=auto` = 23 on the global heads): the pass key 2/3, **26246 and 131003
  back retrieved** (log p -1.94, -1.33), 235890 back not (-3.91). Loss by position: 4.06 (0-1k), 3.16 (4-8k), 4.09
  (8-16k), 4.12 (16-32k), 4.18 (32-64k), 4.20 (64-128k), 4.33 (128-256k): YaRN at 32x costs ~0.1 nats at short
  range against 32K's tables and the loss rises slowly with the position. The global heads at Q23 lose 0.065 % of a
  row's mass to rounding (Q15 at 32K: 3.5 %), output rel. error 0.052 % (Q15 at 32K: 7.2 %). 39-40 min per window on
  the M4 Pro's GPU, 13.0 GB peak memory footprint (the K / V cache of all 96 heads, 2.6 GB; the stored scores of
  the stats chunks, 0.5 GB; the RoPE tables); `runs/ctx256k/next6-l8_T262144_yarn262144_gpu_pbauto.json`.

- `scripts/research/sinkmass.py` (3 x 2048 tokens): no head puts > 20 % of its attention on token 0 (max 19 %, 13 of
  96 above 10 %), every head's output rms is 0.43-2.08x its layer's mean: next6-l8 has no parked heads, so a gate's
  value for it is the general modelling gain, not removing sinks.

## Built from this

- `pbits=N` (15..26, `auto`): the global heads' probabilities in QN when decoding; 15 = the trained integers.
- Integer RoPE / YaRN tables (`tern/intref_rope.py`, `tern/std/ropeint.tern`), the default everywhere; libm's only
  with `rope_int=0`. Against glibc: identical for every table existing checkpoints use (plain to 32K, YaRN 4096 to 8K,
  8192 to 16K, DH 16-128); YaRN to 256K differs in 2 of 25M q entries (near-ties). **On the Mac run
  `uv run python scripts/research/ropeint_diff.py --checkpoints` and see `total differing entries: 0`** before relying
  on it for next6 / L4 / L8 (trained with macOS libm tables).
- YaRN to the context when it exceeds the checkpoint's L (explicit `yarn=` wins); outputs label the tables used.
- `rope_glob=full|partial|none rope_glob_theta=N` and `gate=1` in the trainer, decoders and tools, off by default
  (the L8 fingerprint unchanged); a zero gate is exactly the ungated model (retrofit `from=CKPT gate=1`).
- Untested on Metal: the new and changed GPU kernels ran in the interpreter's simulation only.

## Not adopted (yet)

- Gated short convolutions: the strongest proxy result, but not in the integer trainer (forward, backward, kernels,
  decoder state, lens: days), and causal: diffusion mode (`mixed=`) and self-speculative drafting read masked positions
  inside a block, which a left-only conv cannot see. Decide by an A/B with `mixed=` on (diffusion loss, acceptance)
  and a channel-selectivity check, replacing only short-range local heads (a width-7 conv cannot replace W512 local
  heads or retrieval).
- Sandwich norm, GQA, QK-norm: no measured need (our cache at 256K is ~1.8 GB with the per-head layout).
- LFM3's 128K vocabulary: conflicts with the 3^11 tokenizer.

## Distilling from LFM3

The weights are open (LFM Open License v1.0: derivatives allowed; commercial use licensed only below $10M annual
revenue; a derivative carries the license). Logit distillation fits the trainer's cached top-k teacher
(`teacher_topk=` + `teacher_cache=`, `starts=` for the windows; a float teacher's logits become the cache by
`intref_hybrid.teacher_topk(round(logits * 2^16), K)`) but needs LFM3's tokenizer for the student (the two-level head
takes V <= 2^20), against the 3^11 plan; the cache is ~770 bytes per token at K = 64. Sequence-level distillation
(LFM3-generated long-context / agentic data in our tokenizer) works with today's trainer. Weight transfer: no (other
architecture).

## Open

- The integer A/B of the trainer's new options (d192, 4 layers, layers 1 and 3 global, window 64, seq 256, 2M tokens
  of `data/lfm3_books`, seed 1: base / `gate=1` / `rope_glob=none` / `rope_glob=partial rope_glob_theta=1000000`,
  then `eval` at 1024 and 4096) was running in a cloud container that restarted about hourly; results go here.
- Retrieval past the trained length with `rope_glob=none|partial`: the next6-l8 retrofit on the Mac
  ([next_pretraining.md](next_pretraining.md)), passkey at 16-32K by `ctx256k.py`.
