# Converting SmolLM2-135M to our ternary / integer stack

The question: other groups convert open-weight float models to their own ternary or low-bit stack and continue
pretraining from there. Can we do that with **SmolLM2-135M** (HuggingFaceTB/SmolLM2-135M, Apache-2.0, 2T tokens;
Llama: 30 layers, d576, 9 heads / 3 KV heads, SwiGLU 1536, vocabulary 49152, RMSNorm, RoPE θ = 1e5, tied
embeddings), and would a ternary-converted, healed SmolLM2 beat our from-scratch next6 (114M, ~1.3B tokens in its
last run, `runs/next6/step_317449`)? If so, at what healing cost?

**Answer: SUMMARY_TBD**

Scripts: `scripts/research_smol/` (Python: MLX simulation and training, Hugging Face downloads and tokenizers; the
integer reference is a spec in the style of `tern/intref*.py`). Results: `runs/smol/` (local, not committed).

| file | what |
|---|---|
| `smol.py` | SmolLM2 in MLX with every quantization site explicit (weights per row, the tied E, int8 activations, q / k / v levels, Hadamard rotations), straight-through backward; bits-per-byte and multiple-choice evaluation with modelbench's scoring |
| `check_ref.py` | the float forward against Hugging Face transformers (CPU, float32) |
| `stage1.py` | stage 1: every conversion, no training |
| `init.py` | stage 1b: better ternary starting points (optimal thresholds, activation-weighted, GPTQ, rotations, two trits) |
| `prep_data.py` | the healing text: our training mix re-tokenized for SmolLM2 (`data/smol-heal/train.bin`) |
| `heal.py` | stage 2: quantization-aware continued training (the float QAT proxy) with CE and / or KL to the float teacher |
| `intref_smol.py` | stage 3: the integer forward of the converted model and the conversion to int16 masters + row scales |
| `memguard.sh` | the memory watchdog every run went through (memory_pressure every 2 s, kill below 25 % free) |
| `tables.py` | the tables below from `runs/smol/` |

## Setup

- **The float forward** (`smol.py`, our own MLX code, no mlx-lm) matches transformers' LlamaForCausalLM in float32 on
  CPU within 3.8e-4 in the logits on three prompts, every argmax equal (`check_ref.py`).
- **Evaluation text, comparable across tokenizers.** modelbench's standard windows of next6's benchmark: the first
  64 × 257 tokens of `data/mix-next/valid.bin` (our held-out mix; `runs/bench-next6-final.out`). Each window is
  decoded to bytes with our tokenizer and re-encoded with SmolLM2's (our specials: `<|endoftext|>` → SmolLM2's id 0,
  the chat specials → `<|im_start|>` / `<|im_end|>`, one token each). As in modelbench, the window's first piece is
  context and the rest is scored, and **bits per byte** divide the total loss by the bytes of the scored pieces
  (a special counts 1 byte): 70,158 bytes, exactly modelbench's count for next6 (16,384 next6 tokens, 17,862 SmolLM2
  tokens). next6 on these windows: **1.0783 bpb** (reproduced by `build/modelbench_hybrid ... --only lm --seqs 64`).
  The 256-window set (the first 256 windows, 4× the text) is reported too; SmolLM2 is easier on windows 65-256
  (0.794 vs 0.852 float), so every comparison with next6 uses the 64 windows.
- **Multiple choice** on our harness: `data/tasks` with modelbench's scoring (`docs/modelbench.md`: context and
  choice tokenized separately, acc = largest log-likelihood, acc_norm = per byte of the choice; WinoGrande partial
  scoring), reimplemented in `smol.py`. HellaSwag on its first 2000 items (s.e. ≈ 1.1 points), ARC-E / ARC-C / PIQA /
  WinoGrande complete. next6's numbers are its full-set modelbench results.
- **Healing text** (`prep_data.py`): `data/mix/text/*.train.txt` (never the valid files; the eval windows come from
  the held-out documents) in next-pile's shares (FineWeb-Edu 30 %, python 16 %, math 15 %, Cosmopedia 12 %,
  Wikipedia 9 %, Gutenberg 9 %, chat 7 %, TinyStories 2 %), 248.7M SmolLM2 tokens, documents shuffled.
- **Caveat: contamination.** SmolLM2's pretraining mix is the SmolLM corpus: FineWeb-Edu, Cosmopedia v2, python-edu,
  FineMath, i.e. largely the same sources as our mix. Our held-out documents are held out from *our* training, not
  from SmolLM2's, so some may be in its 2T tokens. At 135M parameters and ~1 epoch over a huge corpus, memorization of
  individual documents is small, but the float SmolLM2's lead on this text is an upper bound on its lead on truly new
  text. The healing curves compare SmolLM2 variants with each other on the same text and are unaffected.

## Stage 1: what conversion destroys (no training)

Variants (`smol.VARIANTS`; weights quantized per output row):

- `int8w`: int8 weights per row (absmax), our matrices' format (the int8 copy W8 = rshr(P, 8) of the int16 master
  with a per-row scale); E int8 per row.
- `act8`: int8 per-token absmax at every matrix input (our forward's quant / inorm outputs: the norm outputs, the
  attention output before W_o, the SwiGLU hidden before W_down, the final norm before the head).
- `kvq4`: q, k (after RoPE) and v quantized per head vector to −4..4 × max/4 (our `qlevels=4`, two balanced trits).
- `trit_E`: the tied embedding / head ternary per row by our `ternarize_rows` rule (|w| > 0.7 mean|w|, least-squares
  row scale), the trainer's `etrit` start.
- `bitnet`: BitNet b1.58's absmean ternary (round(w / mean|w|) clipped to ±1, scale mean|w|, per row) on all
  linears; E int8. `tern_ours`: our rule instead. `tern_ffn` / `tern_attn`: our rule on the FFN / attention only.
- `next6fmt`: exactly next6's format: int8 matrices + trit E + int8 activations + two-trit q / k / v.
- `ours_full`: the ternary scheme: ternary matrices (our rule) + trit E + int8 activations + two-trit q / k / v.
  `ours_int8E`: the same with an int8 E.

| variant | bpb (64) | bpb (256) | KL to float | same top % | HS (2000) acc_norm | ARC-E | ARC-C | PIQA | Wino |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **float** | 0.852 | 0.794 | 0.000 | 100.0 | 44.2 | 64.4 | 28.1 | 68.4 | 53.0 |
| int8w | 0.854 | 0.797 | 0.007 | 96.8 | 44.7 | 64.5 | 28.2 | 68.3 | 53.4 |
| int8w_act8 | 0.885 | 0.826 | 0.093 | 89.8 | 44.4 | 64.3 | 27.8 | 68.0 | 52.2 |
| next6fmt | 6.156 | 6.031 | 14.431 | 0.5 | 28.6 | 28.5 | 20.4 | 52.2 | 48.5 |
| bitnet | 7.469 | 7.279 | 17.946 | 0.0 | 28.9 | 23.8 | 23.0 | 51.8 | 51.8 |
| bitnet_act8 | 7.448 | 7.242 | 17.892 | 0.0 | 29.0 | 23.7 | 23.8 | 52.2 | 50.8 |
| tern_ours | 5.737 | 5.374 | 13.274 | 0.2 | 28.1 | 24.5 | 20.3 | 51.4 | 50.8 |
| ours_full | 6.887 | 6.391 | 16.330 | 0.0 | 28.1 | 24.8 | 23.2 | 51.5 | 48.9 |
| ours_int8E | 5.812 | 5.385 | 13.585 | 0.3 | 28.3 | 23.8 | 20.5 | 51.3 | 50.2 |
| tern_ffn | 9.990 | 9.384 | 24.854 | 0.0 | 27.4 | 23.5 | 21.8 | 52.9 | 52.0 |
| tern_attn | 4.200 | 3.925 | 9.069 | 2.3 | 30.4 | 26.3 | 22.1 | 53.6 | 51.4 |
| trit_E | 4.996 | 5.116 | 11.259 | 3.7 | 33.4 | 31.8 | 21.8 | 54.1 | 50.0 |
| kvq4 | 1.355 | 1.299 | 1.360 | 45.4 | 37.5 | 45.5 | 20.4 | 58.1 | 49.9 |
| act8 | 0.885 | 0.827 | 0.092 | 90.5 | 44.2 | 63.6 | 27.6 | 67.3 | 52.4 |
| next6 (ours, from scratch; full HellaSwag) | **1.078** | - | - | - | 27.5 | 39.2 | 20.0 | 58.5 | 48.9 |

Findings:

- **int8 weights are free** (+0.002 bpb, KL 0.007): SmolLM2 fits our matrices' format as is.
- **int8 activations cost +0.033 bpb** (KL 0.09), all of it from the activations, none from the weights.
- **Two-trit q / k / v cost +0.50 bpb** (KL 1.36): SmolLM2's keys and queries have outlier channels (RoPE pairs
  with large norms), so −4..4 × max/4 zeroes most entries of a head vector. With a per-head Hadamard rotation of q / k
  after RoPE and of v (exact: q·k and W_o's input are unchanged; stage 1b) the same quantization costs 0.11 bpb instead
  of 0.56 (16-window check: float 0.906, act8 + kvq4 1.466 unrotated, 1.016 rotated).
- **A trit E is catastrophic: +4.1 bpb alone** (KL 11.3, 3.7 % same top token). The tied 49152 × 576 table is both
  the input embedding and the output head; ternarizing it post hoc destroys the head's fine logit differences. (Our own
  post-hoc trit E on a d768 hybrid cost +0.50 nats, `docs/next_pretraining.md` "A trit vocabulary table"; SmolLM2's
  narrower d576 head over a vocabulary trained in float is far more fragile.)
- **Ternary matrices destroy the model entirely**: all linears 5.4-7.3 bpb (our rule better than BitNet's absmean,
  5.74 vs 7.47 at 64 windows), losses above ln V (worse than uniform). The FFN alone (9.99) is worse than all
  linears together (5.74): with float attention around a broken FFN the residual stream drifts further. Attention
  alone: 4.20.
- **next6's own format** (int8 matrices) is destroyed too (6.16 bpb), entirely by the trit E and the two-trit q / k /
  v. Every ternary variant's multiple choice is at chance.

As expected, naive conversion leaves nothing; the question is healing.

## Stage 1b: better starting points (no training)

`init.py`, all in the full scheme of `ours_full` (ternary matrices in our format, trits + per-row scale; trit E; int8
activations; two-trit q / k / v). Calibration: X^T X of every linear's input from the float model on 32 × 512 tokens of
the healing text.

- `thr`: per row, the zero threshold and scale minimizing the weight error Σ (w − s t)² (closed form per support; the
  optimal support is {|w| > τ}, scanned over the sorted |w|). E: the same (all methods but `naive`).
- `thr_act`: the same minimizing the output error with the diagonal of X^T X as weights (AWQ-style).
- `gptq`: GPTQ / OBQ compensated rounding to {−s, 0, s} per row, column by column in activation order with the
  inverse-Hessian update (damping 1 % of the mean diagonal, blocks of 128), s from `thr_act`, then s refit by least
  squares on the full H.
- `rot_*`: after online randomized Hadamard rotations (QuaRot / QuIP#): every linear reads its input through
  R_n = diag(±1) H_n / √n (n = 576 = 12·12·4 and 1536 = 12·128: Paley-12 ⊗ Sylvester), W → W R_n; q and k per head
  after RoPE and v per head by the symmetric H_64 / 8 (v's folded into W_o's input). Exact in float (16-window check:
  0.9056 bpb both). It cannot be folded into the residual stream here: the final norm's gain sits between the stream
  and the tied head, so a residual rotation would untie E; the online rotations are integer-friendly instead (±1
  sums; the 1/√n folds into the row scales).
- `*_ffn2`: two trits per FFN weight (s1 T1 + s2 T2, 9 levels: the method on w, then on the residual).

| init | bpb (64) | bpb (256) | HS (2000) acc_norm | ARC-E | ARC-C | PIQA | Wino |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive | 6.880 | 6.372 | 28.2 | 25.7 | 21.6 | 52.8 | 50.2 |
| thr | 6.129 | 5.786 | 28.4 | 26.7 | 21.8 | 51.8 | 51.1 |
| thr_act | 5.674 | 5.225 | 29.1 | 25.7 | 21.4 | 51.5 | 50.4 |
| gptq | 5.383 | 5.179 | 27.9 | 23.8 | 21.9 | 51.8 | 49.3 |
| rot_naive | 6.425 | 6.064 | 27.3 | 24.8 | 22.0 | 51.7 | 49.7 |
| rot_thr | 5.778 | 5.418 | 28.6 | 23.6 | 21.8 | 51.7 | 49.3 |
| rot_thr_act | 6.220 | 5.910 | 26.8 | 25.1 | 22.6 | 52.5 | 48.6 |
| rot_gptq | 5.231 | 4.858 | 27.4 | 26.9 | 19.8 | 50.7 | 49.8 |
| gptq_ffn2 | 5.926 | 5.650 | 27.5 | 25.2 | 19.9 | 50.8 | 48.9 |
| rot_gptq_ffn2 | 5.510 | 5.091 | 29.8 | 26.3 | 20.2 | 52.1 | 48.0 |

- The best start (`rot_gptq`, 5.23 bpb at 64 windows; 4.86 at 256) is still destroyed: the trit E and the
  activation / level quantizers dominate whatever the matrices do. GPTQ helps most among the matrix methods
  (6.88 → 5.38); the rotation adds a little (5.23).
- Two trits on the FFN did not help here (worse than one trit with GPTQ). With the trit E dominating, the extra
  precision in the FFN does not show; and the second GPTQ pass on the first pass's residual is not a joint fit.

## Stage 2: healing (float QAT proxy, MLX)

`heal.py`: the forward of `ours_full` with straight-through quantizers over float32 masters (bf16 compute), AdamW
(β 0.9 / 0.95, no weight decay), global clip 1.0, 2 % warmup then cosine to 10 %, batches of 4 × 512 tokens (2048),
loss CE and / or KL(float SmolLM2 ‖ student) with the float teacher computed on the fly. Peak MLX memory 7.2-7.8 GB
(4 × 512, with the teacher), well under the cap.

Throughput on the M4 Pro (shared, steady state): **3,200 tok/s** with the teacher (KL), **4,100** CE only, **2,700**
with the rotations and the teacher.

### Learning rate, loss, init (1.5M tokens each, bpb on the 64 windows)

| run (ours_full) | 0.5M | 1.0M | 1.5M | HS | ARC-E | PIQA | Wino |
|---|---:|---:|---:|---:|---:|---:|---:|
| CE + KL, lr 1e-4 | 2.389 | 2.204 | 2.150 | 29.0 | 27.0 | 52.3 | 50.1 |
| CE + KL, lr 3e-4 | 2.187 | 1.970 | 1.898 | 28.5 | 28.7 | 53.3 | 51.2 |
| CE + KL, lr 1e-3 | 2.115 | 1.856 | 1.734 | 28.9 | 31.2 | 53.5 | 51.0 |
| CE + KL, lr 3e-3 | 2.129 | 1.915 | 1.822 | 27.6 | 27.1 | 53.0 | 49.9 |
| CE only, lr 1e-3 | 2.167 | 1.969 | 1.875 | 27.8 | 30.1 | 53.4 | 52.3 |
| **KL only**, lr 1e-3 (naive init) | 2.071 | 1.805 | 1.676 | 31.9 | 31.3 | 54.7 | 49.4 |
| KL only, GPTQ init | 2.046 | 1.770 | 1.716 | 29.2 | 29.8 | 54.5 | 50.4 |
| KL only, **rotated**, GPTQ init | 1.648 | 1.492 | 1.452 | 34.2 | 32.9 | 56.0 | 52.6 |
| KL only, **rotated**, float masters | 1.682 | 1.482 | **1.411** | 31.6 | 33.5 | 54.4 | 52.0 |

(HS: HellaSwag acc_norm on 2000 items; ARC-E, PIQA, WinoGrande acc. Starting points: 6.887 naive, 5.452 GPTQ, 5.224
rotated GPTQ, 6.412 rotated float.)

- lr 1e-3 is best (3e-3 overshoots). **Distillation helps**: KL only < CE + KL < CE only (1.676 / 1.734 / 1.875).
- **The rotations are the lever for healing**: 1.676 → 1.41-1.45 at 1.5M tokens. Both rotated runs pass the naive
  init's 1.5M-token bpb (1.676) at about **0.55M tokens, ~2.7× fewer**. GPTQ's better start (5.2 vs 6.4) is gone
  after 1M tokens; float masters (which keep each weight's magnitude below the threshold) heal a little better than
  masters set to the GPTQ trits (1.411 vs 1.452), and without the rotation the GPTQ init does not shorten healing at
  all. So the best start is not what matters; the rotated forward (outliers spread before every quantizer) is.

### The long run

LONG_TBD

## Stage 3: the converted model in the integer trainer (design)

What the float proxy says to build, and what exists. The repo has **two integer trainers**, and SmolLM2 sits between
them:

| | first-generation trainer (`examples/train_int_tensor.tern`, spec `tern/intref.py`, `intref_train.py`, `intref_bwd.py`, `intref_trainstep.py`; `docs/integer_trainer.md`) | the hybrid trainer (`examples/hybrid_int_train.tern`, spec `tern/intref_hybrid.py`; next6) |
|---|---|---|
| matrices | **ternary** (trits + one scale per tensor), stepped by the trit update (latent-free) | int8 copies of int16 masters, **per-row** scales, `srm` |
| FFN | **SwiGLU** (SiLU table over int16 Q11, its backward table `dsilu`) | triadic (codes and a cube) |
| norms | inorm + **subln** before W_o and W_down (BitNet b1.58) | inorm; quant (absmax) before W_o |
| attention | MHA, int16 Q11 q / k / v, RoPE θ 1e4, 1024 positions | MHA, Q12 q / k / v (±256), two-trit q / k / v, YaRN, windows, GPU kernels |
| embedding / head | int8 + per-row scale, tied flat head | trit E, flat or two-level head, distillation (`teacher=`) |
| speed | CPU tensor code (+ some `tgpu_*`) | Metal kernels, ~4k tok/s at next6's shape |

SmolLM2 needs: GQA (3 KV heads for 9 query heads), SwiGLU, no subln, RoPE θ 1e5 to 8192 positions, a tied flat head
over 49152, per-row scales (stage 1: a per-tensor ternary scale is worse than per-row, and int8 per-row is free), and
the rotations of stage 1b (without them two-trit q / k / v and int8 activations cost far more, and healing is 2.7x
slower). Recommended route: **the hybrid trainer with a Llama block**, because its GPU kernels, per-row masters,
trit E, two-trit attention, distillation and growth are what the conversion needs; the SwiGLU forward and backward
come from the first-generation specs (`intref.isilu`, `intref_bwd.isilu_bwd`, `glu_bwd`), which are already integer.

The integer forward, written as a reference (`scripts/research_smol/intref_smol.py`; formats as the hybrid's wherever
the parts are shared):

- residual int32 Q16; `inorm` (tern/intref.py) for the input / post-attention / final norms, gains Q16 from SmolLM2's
  RMSNorm weights (eps 1e-5, as ours);
- every matrix W8 (int8, or trits) with a per-row scale e (Q32, real row = W8 e / 2^32); `lin` = rshr(acc rshr(a e, 24),
  s2) as the hybrid's; q, k, v, gate, up Q12 clamped to ±(2^20 − 1) (±256 real);
- RoPE on halves with Q14 tables for θ = 1e5 and 8192 positions (tables are data: no kernel change);
- two-trit q / k / v per head vector (`levels`, L = 4); scores rshr(q̂·k̂ isq, 23); `iexp`; Q15 probabilities;
  GQA: query head h reads KV head h // 3;
- O → absmax int8 (`quant`) → W_o, added with saturation; SwiGLU: silu(g) = rshr(g σ[clamp(rshr(g, 4), ±4096)], 16)
  with a Q16 sigmoid table over Q8 inputs in [−16, 16] (8193 entries; beyond ±16 the sigmoid is 0 or 1 to 1e-7. The
  first trainer's table maps int16 Q11 inputs, i.e. it clips the gate itself at ±16), h = rshr(silu·up, 8) Q16 →
  quant → W_down;
- head: inorm → `lin` over the tied E (Q16 logits); a flat head (the trainer's `head=flat`) over 49152 × 576 = 28M
  weights, cheaper than next6's two-level head over 177k.
- the rotations: every linear's input through ±1 Hadamards (an integer FWHT: additions only, |x| grows by ≤ √n, the
  1/√n folds into the row scales; n = 576 = 12·12·4 needs the Paley-12 block, n = 1536 = 12·128), q / k after RoPE and
  v per head by H_64. New kernels (or fused into the int8 quantizers' input pass); not in either trainer today.

The conversion (`intref_smol.convert`): per row W8 = round(w / s) with s = max|w| / 127 (int8) or our ternary rule /
GPTQ trits with their row scale; **the int16 master P = W8 << 8** (so rshr(P, 8) = W8 exactly), e = round(s 2^32)
(asserted < 2^29, the trainer's E_MAX), gains round(g 2^16), trit E as the trainer's `etrit` start (P = t << 8), the
optimizer state zero (momentum 0, r2 = 0, c = 0: `srm`'s bias weight c starts the normalizer correctly), `qlevels.npy`
= [4]. For int8 matrices that is a checkpoint the hybrid trainer's `srm` reads as is. For **ternary** matrices, srm
cannot keep them ternary (a row of P = ±256 is renormalized up within steps; the master is an int16 latent): every
matrix would need the trit update the trit E uses (per-tensor normalizer, int8 accumulators; `docs/integer_update.md`),
i.e. `etrit` generalized to all matrices. That is a trainer change (tern/*.c, the GPU kernels): design only here.

Check of the reference against the float simulation: INTREF_TBD

Bounds to check before a real run: SmolLM2's gate / up / q / k / v magnitudes against the Q12 clamp (±256: the
reference counts clamps), the head's logits in Q16 (|ℓ| < 32768), RoPE at 8192 positions (the trainer's T_MAX is
32768), and the attention probabilities' mass at T = 8192 (Corollary 2.6: ±T/2 units of 2^15 in the worst case; the
decoders' `pbits` exists for that).

## Next: grow it, distill from bigger teachers, or convert a bigger model (design note)

The path the owner wants to aim for: convert + heal SmolLM2-135M, then grow it exactly, and distill from bigger
same-tokenizer teachers; or convert a bigger model directly.

**Same tokenizer: verified.** SmolLM2-360M and SmolLM2-1.7B have byte-identical vocabularies and merges to the 135M's
(tokenizer.json compared): 360M is d960, 32 layers, 15 / 5 heads, FFN 2560, θ 1e5, tied; 1.7B is d2048, 24 layers,
32 / 32 heads (no GQA), FFN 8192, θ 1.3e5, tied. Both can be teachers of the 135M student (the KL is over the same
49152 tokens) or be converted themselves. Qwen3-0.6B / 1.7B have a different tokenizer (151k): a separate conversion,
not a teacher for the SmolLM2 family.

**Growth (grow/).** `grow/` is written for the hybrid's tensors (W_qkv, W_o, W_xy, the cube C) and supports depth
(new layers with zero output projections), FFN width (new code rows zero) and residual width with more heads (base
width D0 in the norms). The same three constructions carry over to a Llama block:

- depth: a new layer with W_o = 0 and W_down = 0 is the identity, exact (the standard zero-output growth); its q / k / v
  / gate / up copied from a neighbour;
- FFN width: new SwiGLU units with W_down's new columns 0 (or W_up's new rows 0: silu(g)·0 = 0), exact;
- residual width: new residual dims zero, the norms' divisor kept at D0 (the hybrid's base-width cfg) and every new
  matrix column / row zero; GQA adds the constraint that new query heads attach to KV heads in groups (9/3 → 12/4 or
  15/5 keeps the ratio 3);
- the rotations: a grown D changes the Hadamard size (576 → 768 = 12·64 or 960 = 20·12·4, Paley 12 and 20: both
  exist), so a growth step re-rotates. That is exact in float (un-rotate, grow, rotate) but in integers only if the new
  rotation is a block extension of the old one; the one part of growth that is not just zero padding;
- missing in grow/: the Llama checkpoint layout (q, k, v, o, gate, up, down per layer instead of qkv / xy / C), GQA
  head growth, and the ternary matrices' trit-update state (accumulators) if the matrices are ternary. A few hundred
  lines in `grow/core.py`, the same pattern as `widen` / `new_layer`.

**Compute.** Measured: the QAT proxy at 135M (student + 135M teacher on the fly, bf16 compute, 4 × 512 tokens):
3,200 tok/s, 2,700 with the rotations. The integer trainer at next6's shape (d768 L12, 114M, two-level head):
3.7-4.2k tok/s on Metal (`runs/next6.out`). Estimates by FLOPs per token (6 N for the student's step, 2 N for a
teacher's forward; the proxy runs at ~3.5 TFLOP/s effective):

| what | FLOPs / token | QAT proxy on this Mac | memory (fp32 masters + AdamW, 16 B / param) | 1B tokens |
|---|---:|---:|---:|---:|
| 135M student, 135M teacher | 1.1 G | 3.2k tok/s (measured) | 2.2 GB + activations (7.8 GB peak) | 3.6 days |
| 135M student, 360M teacher | 1.5 G | ~2.3k tok/s | + 0.7 GB (bf16 teacher) | 5 days |
| 135M student, 1.7B teacher | 4.2 G | ~0.8k tok/s | + 3.4 GB | 14 days |
| 360M converted, 360M teacher | 2.9 G | ~1.2k tok/s | 5.8 GB + activations | 10 days |
| 1.7B converted | 13.7 G | ~0.25k tok/s | 27 GB: does not fit 24 GB | — |
| Qwen3-0.6B converted (151k vocabulary) | ~5 G | ~0.7k tok/s | ~10 GB | 16 days |

A teacher's logits can be cached once and reused across students and epochs, but at 49152 × 2 bytes per token the
full rows are too big (1B tokens = 98 TB); a top-64 cache is 256 B / token (25 GB per 100M tokens), so caching only
pays for repeated passes over a fixed set.

**The crowd** (`docs/crowd_training.md`: rounds of K jobs, a replayed fraction verified bit for bit, merges per round)
needs the exact integer trainer (stage 3): the float proxy is not reproducible across machines. With the hybrid
trainer's speed (~4k tok/s per Mac at this size), 1B healing tokens are ~70 Mac-hours; with 25 % of the jobs replayed
for verification, ~87 Mac-hours, e.g. 10 volunteers for 9 hours. Per round every volunteer downloads the checkpoint:
int16 masters for 135M weights are ~270 MB (trit matrices with int8 accumulators: ~160 MB; trits alone at 8/5 bits
~27 MB) and uploads a delta of similar size, compressed.

GROW_VERDICT

## Reproduce

```sh
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M', local_dir='data/smollm2-135m', allow_patterns=['*.json','*.safetensors','*.txt'])"
uv run --with torch --with transformers python scripts/research_smol/check_ref.py
G=scripts/research_smol/memguard.sh; L=runs/smol/log
$G $L uv run python scripts/research_smol/stage1.py                       # runs/smol/stage1.jsonl (~16 min)
$G $L uv run python scripts/research_smol/prep_data.py --tokens 250000000  # data/smol-heal (~1 min, 5 GB RSS)
$G $L uv run python scripts/research_smol/init.py --save rot_gptq          # runs/smol/stage1b.jsonl (~35 min)
$G $L uv run python scripts/research_smol/heal.py RUN --variant ours_full --rot --init rotfloat --ce 0 --kl 1 --lr 1e-3 --tokens 20e6
uv run python scripts/research_smol/tables.py
```

Every run goes through `memguard.sh` alone (one heavy process at a time on the shared 24 GB machine: a stage-1 run beside a
modelbench eval once exhausted it), and MLX is capped (`smol.setup_memory`: the default cache limit is the whole
working set, ~17.8 GB).
