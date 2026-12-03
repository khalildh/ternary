# Ternary-Bonsai-1.7B against our formats

The question: PrismML's Ternary Bonsai models (Qwen3 made ternary, Apache-2.0) are the strongest open ternary-weight
LLMs. What do they score on the text next6 and SmolLM2 were measured on, and what does each of our integer hybrid's
formats cost a strong ternary model with **no training**? Bonsai's weights are ternary already, so unlike the
SmolLM2 conversion (`docs/smollm_conversion.md`) only our activation and scale formats are in question.

**Answer, in a float simulation of our formats (not the integer forward):**

- Bonsai-1.7B scores **0.906 bits per byte** on next6's 64 modelbench windows (next6: 1.078; float SmolLM2-135M:
  0.852, which beats it: both have contamination caveats, below).
- **int8 activations are free** (+0.0001 bpb), and so is the head / embedding as trits with one scale per row
  (`trowE`, +0.0013), our trit E format.
- **One scale per row instead of per group of 128 costs +0.079 bpb** (`trow`). It is the main weight-format cost.
- **Two-trit q / k / v as next6 does them destroy it** (3.05 bpb, top-1 agreement 7 %): Qwen3's per-head q / k norms
  give vectors a few large dimensions, and one absmax scale per head vector rounds the rest to zero. 16 levels are
  still 2.00 bpb.
- **A per-head Hadamard rotation of q, k, v before quantizing fixes most of it** (exact in float, no weight changes):
  8 levels +0.009 bpb, 4 levels +0.24.
- **Everything ours at once, with 8 levels and the rotation (`ours_kvq8_hrot`): 1.002 bpb, below next6's 1.078 with
  no training.** With next6's 4 levels it is 1.480.
- **In next6's own format (int8 matrices with row scales) the weights are lossless (0.9063), and with int8
  activations, a trit E and rotated 8-level q / k / v it is 0.916** (section "In next6's format").

So a short heal (distillation from Bonsai itself, as SmolLM2's) starting from `ours_kvq8_hrot` would begin below
next6. The integer forward (integer softmax, norms, SiLU, RoPE tables) is not measured here; see "What this does not
show".

Script: `scripts/research_bonsai/bonsai.py` (Python: MLX evaluation, Hugging Face tokenizers and the reference
check). Results: `runs/bonsai/eval_w64_*.json`, log `runs/bonsai/eval_w64.log` (local, not committed).

## Setup

- **Model:** `prism-ml/Ternary-Bonsai-1.7B-unpacked` (FP16 safetensors, 3.4 GB, in `data/bonsai/`): Qwen3, 28 layers,
  d2048, 16 query / 8 KV heads of 128, SwiGLU 6144, per-head RMSNorm on q and k, tied embeddings (151,669 tokens),
  RoPE θ 1e6 with YaRN (factor 4, original 8192; YaRN also multiplies cos and sin by 0.1 ln 4 + 1 ≈ 1.139 at every
  length).
- **Its format** (`bonsai.py inspect`): every matrix *and the embedding* is trits times one fp16 scale per group of
  128 inputs: in every group of 64 or 128 all nonzero |w| are equal, in groups of 256 only 0.4-2.5 % are. 31-43 % of
  the weights are zero. Ours: trits (or int8) times one scale per output row.
- **The forward** is our own MLX code with every quantization site explicit (as `smol.py`). It matches transformers'
  Qwen3ForCausalLM in float32 on CPU within **4e-5** on every logit of three prompts, every argmax equal
  (`bonsai.py check`).
- **Evaluation text:** the windows of `docs/smollm_conversion.md`: the first 64 × 257 tokens of
  `data/mix-next/valid.bin` (next6's modelbench windows), decoded to bytes and re-encoded with Qwen3's tokenizer (our
  specials one token each: `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`), the first piece unscored context, bits
  per byte over the scored pieces' bytes (a special counts 1): 70,158 bytes, 16,743 Qwen3 tokens (4.19 bytes per
  token; SmolLM2 3.93, next6 4.28).
- **KL** is KL(float Bonsai ‖ variant) per scored token over the full vocabulary; **top-1** the share of tokens where
  the variant's argmax is the float model's.

Variants (the quantizers are `smol.py`'s, so they are the formats SmolLM2 was measured in):

| name | what |
|---|---|
| `act8` | int8 per-token absmax at every matrix input (our forward's quant / inorm outputs) |
| `kvqL` | q, k (after RoPE) and v per head vector to −L..L × max / L (our `qlevels`; L = 4: two balanced trits, next6) |
| `hrot` | q, k, v rotated per head by H₁₂₈ / √128 before the levels, attention output rotated back: exact in float (q·k unchanged; attention mixes positions only), no weight changes |
| `trow` | every matrix: Bonsai's own trits, one least-squares scale per output row (our matrices' format) |
| `trowE` / `tritE` / `int8E` | the tied E: its trits with a row scale / our `ternarize_rows` rule / int8 per row |
| `ours_*` | `act8` + `trow` + `trowE` + the named q / k / v format |

## Results (64 windows, one model, no training)

| variant | bpb | Δ vs float | KL / token | top-1 |
|---|---|---|---|---|
| float (Bonsai as released) | **0.9063** | | 0 | 1.000 |
| `hrot` (check: must equal float) | 0.9063 | 0 | 0.0000 | 1.000 |
| `act8` | 0.9062 | −0.0001 | 0.0039 | 0.967 |
| `int8E` | 0.9062 | −0.0001 | 0.0000 | 0.996 |
| `tritE` | 0.9076 | +0.0013 | 0.0032 | 0.968 |
| `trowE` | 0.9076 | +0.0013 | 0.0032 | 0.968 |
| `trow` | 0.9849 | +0.079 | 0.145 | 0.834 |
| `trow_all` (`trow` + `trowE`) | 0.9868 | +0.081 | 0.149 | 0.831 |
| `kvq4` | 3.0598 | +2.15 | 6.71 | 0.065 |
| `act8_kvq4` (next6's activations) | 3.0510 | +2.14 | 6.68 | 0.066 |
| `act8_kvq8` | 2.9054 | +2.00 | 6.26 | 0.070 |
| `act8_kvq16` | 2.0005 | +1.09 | 3.55 | 0.219 |
| `act8_kvq4_hrot` | 1.1469 | +0.241 | 0.886 | 0.615 |
| `act8_kvq8_hrot` | 0.9153 | +0.009 | 0.065 | 0.883 |
| `ours_full` (next6's formats: 4 levels, no rotation) | 3.4983 | +2.59 | 7.93 | 0.055 |
| `ours_int8E` | 3.5150 | +2.61 | 7.99 | 0.054 |
| `ours_full_hrot` | 1.4795 | +0.573 | 1.79 | 0.458 |
| **`ours_kvq8_hrot`** | **1.0021** | +0.096 | 0.236 | 0.784 |
| next6 (`runs/next6/step_317449`, its own tokenizer) | 1.0783 | | | |
| SmolLM2-135M float (`docs/smollm_conversion.md`) | 0.852 | | | |

The costs add up nearly independently: `trow` (+0.079) and `act8_kvq8_hrot` (+0.009) sum to +0.088 against
`ours_kvq8_hrot`'s +0.096.

### In next6's format: int8 matrices

next6 trains int8 matrices with one scale per row (the int8 copy of its int16 masters), not trit matrices. Bonsai's
trits times its per-group scales round into that format almost exactly: within a row, each weight is ±s_g or 0, so
int8 per row keeps every group scale to 1 / 127 of the row's largest. Measured (64 windows, `bonsai.py eval --batch 2
--mem 6`; `runs/bonsai/eval_w64_int8.log`):

| variant | bpb | KL / token | top-1 |
|---|---|---|---|
| float | 0.9063 | 0 | 1.000 |
| `int8w`: int8 matrices and E, one scale per row | **0.9063** | 0.0000 | 0.995 |
| next6's format (int8 matrices, trit E, int8 activations) + rotated q / k / v, 8 levels | **0.9163** | 0.070 | 0.879 |
| the same with an int8 E | 0.9152 | 0.066 | 0.880 |
| next6's format + rotated q / k / v, next6's 4 levels | 1.1393 | 0.871 | 0.613 |

**So Bonsai-1.7B's weights fit next6's matrix format with no loss, and the whole of next6's format costs +0.010 bpb
once q / k / v are rotated per head and get 8 levels** (0.916 vs next6's own 1.078). The trit-matrix format
(`trow`, +0.079) is the lossy one: it drops the per-group scales.

## Fitting the integer forward (Bonsai-1.7B)

Before writing the integer Qwen3 forward: do the integer hybrid's proven bounds (`tern/intref_hybrid.py` Cfg) hold at
Bonsai's shape (D = 2048, SwiGLU F = 6144, V = 151,669, 16 / 8 heads of 128)? The asserts today are D <= 1024 and
F <= 4160 (FK = 1), V <= 2^17. Measured: the largest |value| at every site the hybrid clamps, float Bonsai on the
first 16 windows (`scripts/research_bonsai/ranges.py`):

| site | Bonsai max (real) | hybrid format / limit | holds? |
|---|---|---|---|
| residual | 7,875 | Q16 int32: 32,768 | yes (4.2x margin) |
| norm output x^ g | 209 | Q16 int32 | yes |
| norm gains | 136 (input), 153 (post-attn), 68 (k_norm), 9 (q_norm) | the proofs assume < 16 | no: see lin below |
| q / k / v raw (W_q, W_k, W_v outputs) | 299 / 196 / 311 | Q12, clamped at 256 | **no** (q, v) |
| k after k_norm and RoPE | 433 | Q12, clamped at 256 | **no** |
| gate / up | 76 / 88 | Q12, clamped at 256 | yes |
| SwiGLU h | 2,016 | Q16 int32 | yes |
| attention output O | 309 | Q16 int32 | yes |
| largest weight (any row) | 0.62 | row scale e < 2^29 (row max < 16) | yes |

The bounds, recomputed (forward only):

- **lin** (every matrix): acc rshr(a e, 24) <= 127^2 D sqrt(D) |g| 2^29 / 127: 2^56.5 at D = 2048 with |g| < 16, and
  **2^59.8 with Bonsai's gains of 153**: under 2^63, so D <= 1024 is not the forward's limit.
- **W_down at F = 6144**: the static bound (E_MAX = 2^29) is 2^63.6, over. It holds when every row scale
  e < 2^28.4; Bonsai's largest is 2^24.3. So a per-checkpoint check of max e replaces the static F <= 4160.
- **The norms**: sum of squares over D of x shifted to 24 bits: 2^59 at D = 2048.
- **Attention**: q, k, v must be clamped at +-2^21 (512 real) instead of +-2^20 (256 real): the scores q.k isq are
  then <= 2^60.5 (Bonsai's measured: 2^56.6), O <= 2^37. Head size 128 and GQA 16 / 8 are already within bounds.
- **The head at V = 151,669**: the forward's logits and loss hold for N <= 14,159 rows per batch (N V <= 2^31).
- **New in the forward**: Qwen3's per-head RMSNorm on q and k (a 128-wide inorm), and its YaRN RoPE tables (cos and sin
  times 1.139 in Q14: they fit).

So the forward fits with three changes: the static D / F asserts become a per-checkpoint check (max e, the gains),
the q / k / v clamp widens to 2^21, and the q / k norm and Qwen's RoPE tables are added. **Training (LoRA) needs more**,
all in the backward: the head's dX partial sums (127^2 V = 2^31.2 > int32 at V = 151,669), the gain bounds (< 16
assumed), dK^ with 2^21 keys. These are 16 windows' maxima: other text can go higher, and the hybrid counts every
clamp, so a run reports any it hits.

## What this does not show

- **Not the integer forward.** Matrices, E and activations are in our formats, but the norms, softmax, SiLU and RoPE
  run in float32. For SmolLM2 the integer trainer and the float proxy were compared on the same windows
  (`docs/smollm_conversion.md`, "Forward checks"); for Qwen3 that needs the q / k norms and the YaRN tables in an
  integer reference, which does not exist.
- **Whether the trainer takes 8 levels for k and v.** `qlevels=L` and the head rotations (`rot_heads`) exist in
  `tern/intref_hybrid.py`; whether K and V follow L = 8 there, and what 8 levels cost in the trainer's memory and
  WebGPU kernels, is unchecked.
- **Contamination.** Qwen3 was pretrained on tens of trillions of tokens of web text, code and math; our held-out mix
  documents (FineWeb-Edu, python, math, Cosmopedia, Wikipedia, Gutenberg) are held out from our training, not from
  Qwen's. Bonsai's absolute bpb, and its lead over next6, are upper bounds. The variants are compared with each other
  on the same text and are unaffected.
- **Scale.** 1.7B parameters against next6's 114M: the comparison with next6 is not of architectures (see CLAUDE.md:
  don't overclaim the architecture). What is comparable is what each of our formats costs.
- **One model, 64 windows, no multiple choice.** `bonsai.py eval --tasks VARIANTS` runs modelbench's multiple choice
  (smol.py's scoring) and was not run.

## Bonsai 2.5 27B

`prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit` (released 2026-11-24; built from Qwen3.8-27B): 64 layers, d5120, 48
gated-DeltaNet linear-attention layers and 16 full-attention layers (one in 4: 24 query / 4 KV heads of 256, an output
gate, RoPE on 25 % of each head), SwiGLU 17408, 248,320 tokens, an untied head. Its weights are trits times one fp16
scale per group of 128 inputs (MLX 2-bit affine, bias = −scale), and **every matrix works in a rotated basis**: its
input is rotated online by a signed, normalized Walsh-Hadamard transform over blocks of 1024 (`hadamard.json`), the
embedding by the inverse. The trits were found after the rotation: the move that made SmolLM2's conversion heal and
that rescued the 1.7B's q / k / v levels here, applied to the weights.

Script: `scripts/research_bonsai/bonsai25.py`, in the pack's own pinned environment (`data/bonsai/venv-25`: mlx 0.32.0,
mlx-lm 0.31.3, mlx-vlm 0.6.3, transformers 5.5.0; the repo's environment is untouched). It loads the language model
alone through the pack's loader code (`runtime/`, read before use: plain MLX, no I/O beyond the pack; the vision tower
is skipped, 7.1 of the file's 8.0 GB), activations float16 as the pack's loader sets them. Each window runs alone
through the pack's text path (a fresh cache, positions from 0), on the same 64 windows: 70,158 bytes, 17,173 tokens
(4.09 bytes per token). Every file matched `files.json`'s SHA-256. Greedy continuations are sensible ("The capital of
France is" → " Paris."; the Fibonacci recursion completed).

| variant | bpb | KL / token | top-1 |
|---|---|---|---|
| Bonsai 2.5 27B as released (float16 activations) | **0.8080** | 0 | 1.000 |
| + our int8 activations after every rotation | 0.8079 | 0.0004 | 0.993 |
| Bonsai 1.7B (above) | 0.9063 | | |
| SmolLM2-135M float | 0.852 | | |
| next6 | 1.0783 | | |

- 16× the parameters buys 0.098 bpb over the 1.7B on this text; float SmolLM2-135M is only 0.044 behind it. The text
  is our held-out mix (web, code, math, books, chat), likely overlapping all three's pretraining; read the gaps with
  that in mind.
- **int8 activations cost nothing here, ten times less KL than in the 1.7B** (0.0004 vs 0.0039): after the
  rotations, per-token absmax int8 loses almost nothing.
- Not measured on the 27B: our q / k / v levels (only its 16 full-attention layers have them; its DeltaNet layers have
  no counterpart in our hybrid), one scale per row (re-fitting 27B parameters per forward is hours here), multiple
  choice.
- **Memory.** The model needs 9.0 GB at peak (MLX). Loading drove `memory_pressure`'s free figure to 21 % (the file's
  page cache counted beside MLX's copy), below the 25 % rule, so this run alone used the watchdog at 15 %, with the
  user's approval and nothing else heavy running; the lowest reading during the evaluation was 25 %.

## What next

Grafting a compiled tool onto Bonsai-1.7B (the calculator, no conversion needed): [bonsai_graft.md](bonsai_graft.md).

1. **Multiple choice** for float, `act8_kvq8_hrot` and `ours_kvq8_hrot` (`--tasks`; about 20 minutes per variant here).
2. **Heal `ours_kvq8_hrot` by distillation from float Bonsai** in the float QAT proxy (`heal.py`'s recipe, KL only),
   to see how much of its +0.096 a few million tokens recover, before any integer work.
3. **The integer reference for Qwen3** (q / k norms, YaRN tables, GQA 16 / 8, head dim 128) in the style of
   `intref_smol.py`, and its check against this simulation.

Training 1.7B parameters in the integer trainer does not fit this Mac (24 GB); steps 1-2 do.
