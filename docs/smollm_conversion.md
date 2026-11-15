# Converting SmolLM2-135M to our ternary / integer stack

The question: other groups convert open-weight float models to their own ternary or low-bit stack and continue
pretraining from there. Can we do that with **SmolLM2-135M** (HuggingFaceTB/SmolLM2-135M, Apache-2.0, 2T tokens;
Llama: 30 layers, d576, 9 heads / 3 KV heads, SwiGLU 1536, vocabulary 49152, RMSNorm, RoPE θ = 1e5, tied
embeddings), and would a ternary-converted, healed SmolLM2 beat our from-scratch next6 (114M, ~1.3B tokens in its
last run, `runs/next6/step_317449`)? If so, at what healing cost?

**Answer: yes in the float proxy: GO for stage 3, with conditions.** On the 64 windows next6 is measured
on, the float SmolLM2 scores 0.852 bits per byte against next6's 1.078. Converted to our full ternary scheme
(ternary matrices with per-row scales, a trit E, int8 activations, two-trit q / k / v) with no training, it is
destroyed (6.9 bpb, multiple choice at chance). It heals fast once two things are in place: **online Hadamard
rotations** before every quantizer, and **distillation** from the float SmolLM2 (KL only). With both it reaches
**1.151 bpb after 20M tokens** (2 h on this Mac). The curve, fitted with the float teacher as its floor, passes
next6's 1.078 at **~60M tokens** (60-110M across fits; a 3x pessimistic margin still gives ≤ 0.3B) and reaches
~0.95 bpb at 1B tokens. At 20M tokens its multiple choice is already about next6's (HellaSwag acc_norm 35.8 on 2000
items vs next6's 27.5, ARC-E 40.6 vs 39.2, PIQA 57.8 vs 58.5, WinoGrande 50.0 vs 48.9), while the float model is far
ahead (44.2 / 64.4 / 68.4 / 53.0). The conditions: this is a float QAT proxy (float latent masters, straight-through
estimators), not our integer trainer; the rotations, the SwiGLU block and GQA do not exist in the hybrid trainer yet;
ternary matrices would need the trit update on every matrix; and SmolLM2's training data overlaps our held-out
sources, so its lead on this text is an upper bound. Recommendation below ("Recommendation").

**And in next6's own format it is already better after 1.5M tokens.** With int8 matrices instead of ternary ones
(next6's format: int8 matrices, trit E, int8 activations, two-trit q / k / v; what the hybrid trainer trains today),
the rotated, distilled SmolLM2 reaches **1.063 bpb after 1.5M tokens** (10 minutes here), past next6's 1.078, and its
multiple choice is above next6's on every task (HellaSwag 37.4, ARC-E 47.6, ARC-C 22.3, PIQA 60.3, WinoGrande 52.4).
That variant needs no new update rule in the integer trainer, only the Llama block and the rotations.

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
- **Two-trit q / k / v cost +0.50 bpb** (KL 1.36). With levels −4..4 × max/4 per head vector, a few large entries
  set the scale and most entries round to 0 (outlier channels; not measured per channel). A per-head Hadamard rotation
  of q / k after RoPE and of v (exact: q·k and W_o's input are unchanged; stage 1b) spreads them: int8 activations +
  two-trit q / k / v together cost 0.11 bpb rotated instead of 0.56 (16-window check: float 0.906, 1.466 unrotated,
  1.016 rotated).
- **A trit E is catastrophic: +4.1 bpb alone** (KL 11.3, 3.7 % same top token). The tied 49152 × 576 table is both
  the input embedding and the output head; ternarizing it post hoc breaks both. (Our own post-hoc trit E on a d768 hybrid
  cost +0.50 nats, `docs/next_pretraining.md` "A trit vocabulary table"; SmolLM2's d576 table, trained in float, is far
  more fragile; why is not measured.)
- **Ternary matrices destroy the model entirely**: all linears 5.4-7.3 bpb (our rule better than BitNet's absmean,
  5.74 vs 7.47 at 64 windows), losses above ln V (worse than uniform). The FFN alone (9.99) is worse than all
  linears together (5.74), not explained here (both are far past usable). Attention alone: 4.20.
- **next6's own format** (int8 matrices) is destroyed too (6.16 bpb), entirely by the trit E and the two-trit q / k /
  v. With ternary matrices the multiple choice is at chance; with a trit E alone or two-trit q / k / v alone it is
  well below float but above chance.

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
- Two trits on the FFN did not help here (worse than one trit with GPTQ: 5.93 vs 5.38). Possible reasons, not tested:
  with the trit E dominating, the FFN's extra precision does not show, and a second GPTQ pass on the first pass's
  residual is not a joint fit.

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
| next6's format (int8 matrices), KL only, rotated, float masters | 1.242 | 1.126 | **1.063** | 37.4 | 47.6 | 60.3 | 52.4 |

(HS: HellaSwag acc_norm on 2000 items; ARC-E, PIQA, WinoGrande acc. Starting points: 6.887 naive, 5.452 GPTQ, 5.224
rotated GPTQ, 6.412 rotated float, 5.423 next6's format rotated. The last row: `heal_next6fmt_rot`, micro-batches
2 × 512 accumulated twice; ARC-C 22.3.)

- **Ternary matrices are most of the healing cost**: with int8 matrices (all else equal: trit E, int8 activations,
  two-trit q / k / v, rotations, KL) the 1.5M-token bpb is 1.063 instead of 1.411, past next6.
- lr 1e-3 is best (3e-3 overshoots). **Distillation helps**: KL only < CE + KL < CE only (1.676 / 1.734 / 1.875).
- **The rotations are the lever for healing**: 1.676 → 1.41-1.45 at 1.5M tokens. Both rotated runs pass the naive
  init's 1.5M-token bpb (1.676) at about **0.55M tokens, ~2.7× fewer**. GPTQ's better start (5.2 vs 6.4) is gone
  after 1M tokens; float masters (which keep the sub-threshold magnitudes) heal a little better than
  masters set to the GPTQ trits (1.411 vs 1.452), and without the rotation the GPTQ init does not shorten healing at
  all. So the best start is not what matters; the rotated forward (outliers spread before every quantizer) is.

### The long run

`long_rot_kl_20m`: the rotated forward, float masters (`--init rotfloat`), KL only, lr 1e-3, 20M tokens (9765
steps of 2048 tokens: 2 × 512, two accumulated, after two restarts: the memory guard stopped earlier attempts while
other jobs ran; the restarted run uses the smaller micro-batch, 5.8 GB peak, 2,460 tok/s), cosine to 10 %.

| tokens | 2M | 4M | 6M | 8M | 10M | 12M | 14M | 16M | 18M | 20M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bpb (64 windows) | 1.440 | 1.367 | 1.301 | 1.278 | 1.250 | 1.223 | 1.191 | 1.170 | 1.155 | **1.151** |

At 20M tokens: 1.147 bpb on the 256 windows; HellaSwag acc_norm 35.8 (2000 items), ARC-E 40.6, ARC-C 21.6, PIQA 57.8,
WinoGrande 50.0.

| model | bpb (64) | HS | ARC-E | ARC-C | PIQA | Wino | training tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M float | 0.852 | 44.2 | 64.4 | 28.1 | 68.4 | 53.0 | 2T |
| **converted + healed, 20M tokens** (float proxy) | 1.151 | 35.8 | 40.6 | 21.6 | 57.8 | 50.0 | 2T + 20M |
| next6 (integer, from scratch) | 1.078 | 27.5* | 39.2 | 20.0 | 58.5 | 48.9 | ~1.3B (last run) |

(*next6's HellaSwag is on all 10042 items, SmolLM2's on the first 2000; s.e. ≈ 1.1 points.)

**Extrapolation** (`extrapolate.py`): bpb(T) = 0.852 + a T^−b with the floor fixed at the teacher's bpb (KL-only
distillation cannot pass its teacher): a = 44.8, b = 0.296 (rms 0.015) on the evals from 2M on: next6's 1.078 at
**57M tokens**, 1.044 at 100M, 0.949 at 1B, float + 0.1 at 0.9B. Without the last point 59M. The late points
benefit from the cosine decay, which makes the fit optimistic; fitting only up to 12M (mostly at high lr) gives
~83M. A free floor fits c ≈ 0 (no visible floor yet; 39M to 1.078) and is unphysical past the teacher. So: **passes
next6 per byte at ~0.05-0.1B tokens in the proxy**, well inside the 1-2B budget, and ends near ~0.95 bpb at 1B.

Healing cost in this proxy: 60-110M tokens at 2,500-3,200 tok/s is 6-12 hours of this Mac; 1B tokens is 4-5 days,
the cost of next6's last run (1.3B tokens, 4 days in the integer trainer).

## Stage 3: the converted model in the integer trainer (design)

(Built and measured: "Stage 3: measured in the integer trainer" below.)

What the float proxy says to build, and what exists. The repo has **two integer trainers**, and SmolLM2 sits between
them:

| | first-generation trainer (`examples/train_int_tensor.tern`, spec `tern/intref.py`, `intref_train.py`, `intref_bwd.py`, `intref_trainstep.py`; `docs/integer_trainer.md`) | the hybrid trainer (`examples/hybrid_int_train.tern`, spec `tern/intref_hybrid.py`; next6) |
|---|---|---|
| matrices | **ternary** (trits + one scale per tensor), stepped by the trit update (latent-free) | int8 copies of int16 masters, **per-row** scales, `srm` |
| FFN | **SwiGLU** (SiLU table over int16 Q11, its backward table `dsilu`) | triadic (codes and a cube) |
| norms | inorm + **subln** before W_o and W_down (BitNet b1.58) | inorm; quant (absmax) before W_o |
| attention | MHA, int16 Q11 q / k / v, RoPE θ 1e4, 1024 positions | MHA, Q12 q / k / v (±256), two-trit q / k / v, YaRN, windows, GPU kernels |
| embedding / head | int8 + per-row scale, tied flat head | trit E, flat or two-level head, distillation (`teacher=`) |
| speed | tensor ops (with GPU entry points `tgpu_*`); not measured here | Metal kernels, ~4k tok/s at next6's shape (`runs/next6.out`) |

SmolLM2 needs: GQA (3 KV heads for 9 query heads), SwiGLU, no subln, RoPE θ 1e5 to 8192 positions, a tied flat head
over 49152, per-row scales (our format; int8 per row is free, stage 1; a per-tensor scale was not tried), and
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

Check of the reference against the float simulation: `intref_smol.py --variant int8w_act8` (the variant whose model works without healing: int8 weights per
row, int8 E, int8 activations), 4 eval windows of 64 tokens: the integer logits against the float simulation of the
same quantizers have nll 2.406 / 3.053 / 5.209 / 3.426 vs 2.373 / 3.050 / 5.125 / 3.432 (mean +0.03 nats), KL 0.04-0.14,
no clamped entry anywhere (q, k, v, gate, up at Q12 ±256; the residual at Q16). The differences are rounding
boundaries, not a format error: in layer 0, 46 of 4608 int8 norm codes differ by one level from the float
quantizer's (the Q16 product v = x g truncates before the int8 rounding), independent noise of the size of the int8
quantization itself (act8 costs KL 0.09 against float). Position 0 carries most of the KL (6.2 nats there, 0.002-0.08
elsewhere): SmolLM2's first token is an attention sink with **massive activations** (the residual reaches 15,500 at
layer 11, 47 % of Q16's ±32768, and the SwiGLU hidden 2,300), so its rounding errors are amplified. The converted
variants that are destroyed before healing (next6fmt, ours_full) are chaotic and their integer and float runs
diverge (as two float runs with different rounding would); the meaningful check is on a healed checkpoint, which needs
the rotations in the integer reference (an integer FWHT; not written yet). The trit rows whose least-squares scale
passes E_MAX (0.125 real) are stored as ±2^k in the int8 copy with e / 2^k (exact).

Bounds: the first-token residual uses half of Q16's range in the float model; a healed or grown model could
overflow. Options: a Q15 residual for this model, or a clamp policy for the sink token (it is position 0 of every
window), measured before a real run. Also to check before a real run: the gate / up / q / k / v magnitudes of the
healed model against the Q12 clamp (±256: the reference counts clamps; none on the float model's windows above), the head's logits in Q16 (|ℓ| < 32768), RoPE at 8192 positions (the trainer's T_MAX is
32768), and the attention probabilities' mass at T = 8192 (Corollary 2.6: ±T/2 units of 2^15 in the worst case; the
decoders' `pbits` exists for that).

## Stage 3: measured in the integer trainer

The design above, built: SmolLM2 in the hybrid trainer (`examples/hybrid_int_train.tern`, spec `tern/intref_hybrid.py`)
with the Llama block, the online rotations and ternary matrices, every integer the same in the spec, the tensor code and
the Metal kernels (`tests/test_hybrid_llama.py`: 13 tests, interpreter CPU / GPU simulation and compiled CPU / Metal,
4 training steps each, every parameter and optimizer integer compared). Results in `runs/smol-int/` (local).

**What was added** (options of `hybrid_int_train`; cfg.npy entries 15-16):

- **The Llama block** (cfg `KV`, `FK`): GQA (`KV` key / value heads; the projection `D + 2 KV DH` rows wide is copied to
  the H-head layout, `gqa_expand`, and its gradient summed back per head, `gqa_reduce`, so the attention kernels are
  unchanged), SwiGLU (`FK = 1`: `xy` = [gate; up], `C` = W_down; silu from a Q16 sigmoid and a Q14 silu' table over Q8
  inputs in [-16, 16], built from `iexp` only: the same table on every machine), θ 1e5 by `rope_glob_theta=100000`
  (the integer RoPE tables), the flat tied head, no subln.
- **Rotations** (`RUN/rot.npy`, the signs [s_D | s_F]): u = clamp(rshr(s ⊙ H v, bitlen(n) / 2)) before the int8 levels
  of the attention and mlp norms' outputs, of O and of SwiGLU's h (H = Paley-12 ⊗ Paley-12 ⊗ H_4 for 576, Paley-12 ⊗
  H_128 for 1536: additions only, one threadgroup per row, `hrot`), q and k per head by H_64 / 8 after RoPE (v's H_64
  is folded into W_v and W_o); the backward by H^T. The norms' outputs are rotated as x̂ g in Q16 (`norm_y`), which
  bounds the rotated value for every input (|u| ≤ √D ‖y‖ / 32 < 2^31 while the gains stay below 1820). A first
  version rotated rshr(x g, 16) (the residual's units, not normalized): as the residual grew during healing the
  rotated rows clamped (10^9 forward clamps by step 100) and the heal diverged; with `norm_y` it never clamps. The
  1 / √n lives in the converted weights (`intref_smol.py --rot`, `rotate_float`: W → W Hᵀ diag(s) 2^r / n).
- **Ternary matrices** (`ttrit=1`, `tgamma=` / `ttau=` / `tfrac=` / `tlr=` as E's `egamma=` ...): every matrix but E
  stepped by the trit update (per-tensor normalizer, int8 accumulators at 5 fractional bits: `etrit` generalized,
  `trit_step`; on the GPU `etrit_row` per matrix in the step's batch), its state in every checkpoint (NAME.tacc / .tk
  / .tst / .tr2hi / .tr2lo). SmolLM2's q / k / gate / up rows have trit scales up to 26× the trainer's row-scale bound
  E_MAX (0.125 per trit): such a row keeps W8 = t 2^k (k ≤ 6; `trit_rows`), the update steps t. It stays ternary
  (one scale per row: e 2^k).
- **Conversion** (`scripts/research_smol/intref_smol.py --ckpt DIR [--variant V] [--rot] [--kvq L]`): a trainer state
  (int16 masters `W8 << 8`, row scales, gains, qlevels.npy, rope_glob.npy, rot.npy). The residual is carried as x / 4
  (E, W_o, W_down / 4, the final gain × 4: the same float function) so that a trit E fits E_MAX (85 % of SmolLM2's
  embedding rows have trit scales above 0.125); it also moves the first-token sink 4× further from Q16's bound.
  `int_data.py`: the trainer's data dir `data/smol-int` (the healing text, next6's 64 windows one per 512-token slot
  with their loss mask: the trainer's val is smol.py's bpb exactly). `int_bounds.py`: a state's overflow margins.
- A teacher's forward-only context keeps one set of per-layer activations (~2 GB less at this shape).

**Forward checks.** `intref_smol.py`'s integer forward equals the hybrid spec's (`--hybrid`: equal logits); the
compiled trainer on Metal equals the spec at the real shape (the 64 windows, 4 × 512 tokens per batch: the loss sums
19,679,156,832 both, next6's format; the rotated format's first batch equal too). The converted models' bpb on the 64
windows (no training), integer trainer vs the float fake-quant proxy:

| converted (no training) | integer trainer | float proxy |
|---|---:|---:|
| next6's format (int8 matrices, trit E, int8 activations, two-trit q / k / v) | 6.12 | 6.16 |
| the same, rotated | 5.35 | 5.42 |
| ternary matrices + trit E, rotated | 5.02 | 5.22 (GPTQ init) |
| teacher: int8 matrices and E, int8 activations, two-trit q / k / v, rotated | **0.954** | |

**Throughput** (batch 4 × 512, M4 Pro, Metal): next6's format 3,070 tok/s; rotated 2,200; ternary + rotated +
the integer teacher's forward (full KL) 1,730 (the proxy: 2,700 with rotations and its float teacher).

**M1: does the integer trainer heal like the proxy?** Yes, in next6's format without rotations, CE only, 1.5M tokens
(both: warmup 10 %, cosine to 10 %): integer 1.273 bpb at lr 6.7e-4 (the trainer's 2e-3 × 192 / D; 1.334 at 1e-3),
the proxy 1.282 at its best lr 1e-3. Rotated (integer, CE): **1.205**.

| tokens | 0.3M | 0.6M | 0.9M | 1.2M | 1.5M |
|---|---:|---:|---:|---:|---:|
| next6 format, CE, integer (lr 6.7e-4) | 1.827 | 1.603 | 1.443 | 1.328 | 1.273 |
| the same, lr 1e-3 | 2.013 | 1.658 | 1.538 | 1.382 | 1.334 |
| the same, rotated, integer | 1.750 | 1.565 | 1.368 | 1.252 | **1.205** |
| next6 format, CE, float proxy (lr 1e-3) | | | | | 1.282 |
| ternary + rotated, KL to the int8 teacher, integer (trit update) | 2.910 | 2.265 | 2.007 | 1.864 | **1.828** |
| ternary + rotated, KL to float, float proxy (float masters, AdamW) | 1.682 (0.5M) | | 1.482 (1.0M) | | 1.411 |

**M3: ternary matrices heal slower in the integer trainer than in the proxy.** The trit update (latent-free: a
trit moves when its accumulator passes ±2 levels) reaches 1.828 bpb at 1.5M tokens where the proxy's float latent
masters with AdamW reach 1.411. Its settings at 0.6M tokens (bpb): γ 5e-4 / τ 0.05 (E's defaults) 2.265, γ 2.5e-4 /
τ 0.025 (the same pressure η, half the decay) 2.252, γ 2e-3 2.714, η × 4 (τ 0.0125) 2.655, η / 2 (τ 0.1) 2.435, γ
2.5e-4 / τ 0.05 2.485: the defaults (or half the decay) are best; more pressure or more decay is worse.

**Bounds (overflow).** `int_bounds.py` on 2 windows (the largest value before each clamp; Q16's int32 range is
±32768 real): the converted model's first-token sink reaches 15 % of the residual's range (with the x / 4 carry);
after 1.5M CE tokens unrotated it reaches **36 %** (2.3× in 1.5M tokens: the sink grows with training); in the
rotated ternary heal 3.5 % (the sink shrank). q / k / v / gate / up peak at 2^18.0-2^18.3 of their Q12 clamp 2^20, the
logits at 2^20.4-2^21.2 of 2^31, the rotated rows at 2^27.7 of 2^31. No forward clamp counted in any of these runs (the
trainer's `sat` second counter stayed 0). Policy: keep the counted clamps (no Q15 residual), carry the residual as x /
4, and watch `sat`'s forward count in the long run; an unrotated long heal would need a check every few M tokens.

**M4: the long heal (stopped at 37.5M tokens).** The fully ternary model: rotated, KL only to the int8 teacher
(0.954 bpb: the floor a KL-only student can approach), the trit update at E's defaults, batch 4 × 512, WSD (1M warmup,
the plan: stable to 80M then a linear decay to 10 % by 100M), at 1,680-1,720 tok/s (~16 h for 100M). The run was stopped
at 37.5M tokens, still at constant lr, when the work turned to distilling into next6 itself (a converted SmolLM2 does not
improve our own architecture). bpb on next6's 64 windows (the trainer's val, every 1.5M tokens):

| tokens | 1.5M | 3M | 4.5M | 6M | 9M | 12M | 15M | 19.5M | 22.5M | 27M | 30M | 33M | 36M | 37.5M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| integer, ternary, trit update (constant lr) | 1.799 | 1.511 | 1.427 | 1.377 | 1.322 | 1.305 | 1.276 | 1.264 | 1.236 | 1.233 | 1.227 | 1.224 | 1.222 | **1.214** |
| float proxy (`long_rot_kl_20m`: float masters, AdamW, float teacher, cosine over 20M) | | 1.440 (2M) | 1.367 (4M) | 1.301 | 1.278 (8M) | 1.223 | 1.191 (14M) | 1.155 (18M) | | | | | | |

- **It did not cross next6's 1.078.** At 37.5M tokens it was 0.136 bpb above it, and flattening at constant lr: about −0.01 bpb
  per 4.5M tokens over the last 15M. A fit with the teacher as its floor (`extrapolate.py --int --floor 0.954`, the points
  to 10.5M) puts the crossing at ~150-170M tokens; a free-floor fit plateaus at 1.12-1.17. Neither includes the planned
  decay, so the crossing at ≤ 100M is not measured.
- **It heals more slowly than the proxy:** +0.08 bpb at 6M, +0.08 at 12M, +0.11 at ~19M. Part of this is the
  schedule (the proxy decays over its 20M; this run was at peak lr throughout), part is the latent-free update itself
  (M3: 1.828 vs 1.411 at 1.5M with the same schedule).
- **Bounds and resumes:** no forward clamp in 18,300 steps (the second `sat` count stayed 0). Stopping and resuming is
  exact: the resumed train losses equal the stopped session's bit for bit (also with `attn=recompute`, which the
  resumed sessions used: the same integers, 0.6 GB less).
- **Memory:** the run (student, teacher, rotations) holds ~15 GB with ~35 % free on this Mac. The memory guard
  (kill below 25 % free) stopped it twice, at 09:52 and at 14:18 (18 % free). The run's own footprint had no trend, and
  memory was back at 77-78 % right after each kill: something outside the run took about 4-5 GB (not identified). A
  loop resumed it from the last checkpoint (≤ 15 min lost each time).
- Not done: the multiple-choice scores of the stopped checkpoint (`examples/modelbench_hybrid.tern` now scores a
  Llama-block checkpoint: the scored forward and the rotations; no decoder benches), and the decay phase.
- Caveat as before: SmolLM2's pretraining data overlaps the sources of these windows.

State: `runs/smol-int/m4_long/step_18325` (37.5M tokens), archived with its start and teacher ([archive.md](archive.md)).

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
needs the exact integer trainer (stage 3): the float proxy is not reproducible across machines. If a Llama block runs
at the hybrid trainer's speed at next6's shape (~4k tok/s per Mac; an assumption), 1B healing tokens are ~70 Mac-hours; with 25 % of the jobs replayed
for verification, ~87 Mac-hours, e.g. 10 volunteers for 9 hours. Per round every volunteer downloads the checkpoint:
int16 masters for 135M weights are ~270 MB (trit matrices with int8 accumulators: ~160 MB; trits alone at 8/5 bits
~27 MB) and uploads a delta of similar size, compressed.

**Which of these the numbers make worth it.** The 135M conversion is the one to do first: it heals past next6
in ~0.1B proxy tokens, and every larger option costs 2-10x the time per token on this Mac. Distilling the 135M from
the 360M teacher (same tokenizer, +40 % time per token) is the cheap next lever, since KL to the teacher was the best
loss and a ternary student is far from its float teacher's 0.852; the 1.7B teacher is 4x slower per token and only
worth it with cached top-k logits over a fixed set or on the crowd. Converting the 360M directly (1.2k tok/s, 5.8 GB of
optimizer state) is feasible here and the natural step after the 135M pipeline is exact; the 1.7B and Qwen3 do not
fit the QAT proxy's memory (fp32 masters + AdamW) on 24 GB, and Qwen3 also brings a new tokenizer. Growth (zero-output
layers / FFN units) of the healed 135M is exact and cheap to add to grow/ once the Llama layout exists, but growing a
model that already has a bigger same-family float teacher is the weaker option: converting the bigger model inherits
its 2T tokens of training.

## Recommendation

1. **GO for stage 3, int8 matrices first.** The exact path that needs the least new trainer code: SmolLM2 in the
   hybrid trainer's own format (int8 matrices via `srm` with int16 masters, trit E, two-trit q / k / v, int8
   activations: `next6fmt`) with a Llama block (SwiGLU forward / backward from the first-generation specs, GQA, θ 1e5
   tables, the flat tied head) and the online rotations. In the proxy this format passes next6 after 1.5M tokens
   (1.063 bpb, every multiple-choice task above next6's), so the exact run can be short. Ternary matrices are a second
   step: they need the trit update on every matrix (a trainer change), and they cost far more healing (1.151 after
   20M tokens; ~60-110M to pass next6).
2. Before that, in the proxy: confirm the curve with a longer, WSD-scheduled run (100M tokens, ~11 h) so the 60-110M
   crossing is measured, not fitted; and run the same healing with an integer-faithful latent (trit update on the
   matrices instead of float latent masters) to see how much the float latent flatters the curve.
3. Use the 360M as the teacher once the 135M pipeline is exact.
4. Keep the contamination caveat in any comparison: evaluate also on text outside SmolLM's sources (PG-19 test, or our
   own tern / synthetic held-out sets) before claiming the converted model beats next6 per byte.

## Reproduce

```sh
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M', local_dir='data/smollm2-135m', allow_patterns=['*.json','*.safetensors','*.txt'])"
uv run --with torch --with transformers python scripts/research_smol/check_ref.py
G=scripts/research_smol/memguard.sh; L=runs/smol/log
$G $L uv run python scripts/research_smol/stage1.py                       # runs/smol/stage1.jsonl (~16 min)
$G $L uv run python scripts/research_smol/prep_data.py --tokens 250000000  # data/smol-heal (~1 min, 5 GB RSS)
$G $L uv run python scripts/research_smol/init.py --save rot_gptq          # runs/smol/stage1b.jsonl (~35 min)
$G $L uv run python scripts/research_smol/heal.py RUN --variant ours_full --rot --init rotfloat --ce 0 --kl 1 --lr 1e-3 --tokens 20e6 --batch 2 --accum 2
$G $L uv run python scripts/research_smol/heal.py RUN2 --variant next6fmt --rot --init rotfloat --ce 0 --kl 1 --lr 1e-3 --tokens 1.5e6 --batch 2 --accum 2
uv run python scripts/research_smol/extrapolate.py RUN
uv run python scripts/research_smol/tables.py
# stage 3, the integer trainer (examples/hybrid_int_train.tern; build it with uv run python -m tern.ternc ... -o build/hybrid_int_train)
uv run python scripts/research_smol/int_data.py data/smol-int
uv run python scripts/research_smol/intref_smol.py --ckpt runs/smol-int/conv_full_rot --variant ours_full --rot
uv run python scripts/research_smol/intref_smol.py --ckpt runs/smol-int/teacher_int8_rot --variant int8w_act8 --kvq 4 --rot
$G runs/smol-int/m4_long.log build/hybrid_int_train train runs/smol-int/m4_long from=runs/smol-int/conv_full_rot \
  teacher=runs/smol-int/teacher_int8_rot data=data/smol-int batch=4 seq=512 tokens=100000000 sched=wsd \
  warmup_tokens=1000000 decay=0.2 etrit=1 ttrit=1 eval_tokens=32768 ckpt_every=733 attn=recompute
uv run python scripts/research_smol/extrapolate.py runs/smol-int/m4_long --int --floor 0.954
```

Every run goes through `memguard.sh` alone (one heavy process at a time on the shared 24 GB machine: a stage-1 run beside a
modelbench eval once exhausted it), and MLX is capped (`smol.setup_memory`: the default cache limit is the whole
working set, ~17.8 GB).

## Distilling SmolLM2 into next6 (cross-tokenizer)

The question after stage 3: can SmolLM2-135M (0.852 bpb on the 64 windows) improve **next6 itself** (the integer
hybrid, its 3^11 tokenizer, 1.078) as a teacher? The two tokenizers differ, so the teacher's targets are computed
offline and mapped onto next6's tokens. **Answer: not with this projection.** The best variant ties the control
(+0.0008 bpb); targets built from the teacher alone are worse (+0.008 to +0.029), most of all on non-English text but
also on English.

**Method** (`scripts/research_smol/kd_cache.py`, `scripts/research_kd/`):
- windows: 4,882 × 2 × 1024 tokens of next-pile's train.bin at random starts (the trainer's `starts=` file); each
  window decoded to bytes with next6's pieces and re-tokenized for SmolLM2 (float, bf16, MLX), which scores every token;
- alignment: a next6 target is covered when its bytes start and end on SmolLM2 token boundaries (no special token
  inside): **96.4 %** of the trained positions;
- targets, as a hybrid_int_train teacher cache (`teacher_cache=` with the two-level teacher part: p Q24 and log p
  Q16 on K = 8 ascending ids, the rest a tail bucket): **p\*** = the product of SmolLM2's probabilities of the tokens
  spanning the target's bytes (B); C adds the teacher's other first tokens whose bytes are a whole next6 token and not a
  prefix of the target's (`--alts`, p(c) each; mean mass 0.38 next to p\*'s 0.37); uncovered rows and the control
  arm A one-hot (exactly CE). Teacher cost: 13.5k tokens/s (7.6k with the alternatives), 12 min and 1.7 GB per 10M
  tokens. Training through the cache uses the dense two-level head: 1,960 tok/s at batch 2 × 1024 (next6: 4.2k).
- the teacher is the better model on these positions: 2.59 / 2.64 nats per next6 token on train / held-out
  next-pile windows, next6 3.10 / 3.19.

**The control had to be made faithful first.** Continuing next6 (from=step_317449 with its optimizer) at any lr above
0 raised its val (3.195 → 3.29 nats in 0.5M tokens at its own final lr): a `from=` run took its own lr= as the trit
update's peak, so E's trit update ran at 10× its final strength. With E at next6's final strength (egamma=0.00005;
the trainer now keeps the source's peak: `peak=`, docs/integer_hybrid.md "Trit E") the control holds next6 exactly.
Every earlier arm (B, C at a re-warmed lr; their 1M-token variants) ran at that 10× pressure and is not reported.

**Results** (next6 continued at its final lr 26844, constant, 5M tokens, the same windows, seed 1; bpb on next6's 64
windows, modelbench lm):

| arm | target | bpb | vs A |
|---|---|---:|---:|
| next6 (start) | | 1.0783 | |
| A | CE (one-hot cache) | 1.0784 | |
| C | the teacher's p\* and alternatives (no CE) | 1.1072 | +0.029 |
| Cw | C only in windows where the teacher beats next6 by ≥ 0.1 nats (85.6 % of windows) | 1.1008 | +0.022 |
| E α0.2 | 0.2 C + 0.8 CE in English prose windows (55.9 %), CE elsewhere | 1.0792 | +0.0008 |
| E α1 | C in English prose windows, CE elsewhere | 1.0864 | +0.008 |

Per source (next-pile valid, nats per token, the first 64k tokens of each file):

| source | A | C | Cw | E α0.2 | E α1 |
|---|---:|---:|---:|---:|---:|
| fineweb-edu | 3.974 | 4.032 | 4.021 | 3.973 | 3.995 |
| cosmopedia | 3.072 | 3.125 | 3.116 | 3.073 | 3.096 |
| wikipedia (en) | 3.953 | 4.018 | 4.004 | 3.956 | 3.985 |
| gutenberg | 4.157 | 4.229 | 4.218 | 4.158 | 4.196 |
| wiki_de | 4.663 | 5.258 | 4.748 | 4.666 | 4.674 |
| wiki_es | 4.243 | 4.807 | 4.371 | 4.242 | 4.258 |
| europarl | 4.424 | 5.113 | 4.519 | 4.422 | 4.428 |
| python | 2.210 | 2.309 | 2.281 | 2.210 | 2.225 |
| math | 2.753 | 2.827 | 2.801 | 2.753 | 2.767 |
| tern | 2.484 | 2.595 | 2.565 | 2.487 | 2.499 |
| chat | 2.187 | 2.295 | 2.267 | 2.190 | 2.241 |

- The teacher's targets hurt most where SmolLM2 is weak (de / es / europarl: +0.5-0.7 nats under C), but also on
  English (+0.02-0.07), even when they are applied to English windows only (E α1). Mixed at α = 0.2 they are neutral
  everywhere (within 0.003).
- In the earlier (10× E) rounds the same ordering held: the true token's soft target p\* alone (no alternatives) was
  worse than C, and a per-position gate (p\* > next6's q\*) did not help.
- So the limit is the projection, not the teacher: a byte-aligned next-token distribution of another tokenizer, mapped
  by exact strings, is a poor target for next6's tokens (the alternatives over-weight tokens next6 would merge with what
  follows; p\* says nothing about the rest of the distribution). Bigger SmolLM2 teachers would carry the same
  projection; a better route would be a teacher on next6's own tokenizer, or a byte-level objective.
- One seed: A, E α0.2 and the rest share the data and the seed, so the +0.02-0.03 gaps are clear; +0.0008 is not.
- next-pile's valid_wiki_fr (next6 0.52 nats) is degenerate: 2 % unique tokens in its first 64k, and 5 of 8 random
  16-token chunks occur verbatim in train.bin (wiki_de: 0 of 8); its deltas mean nothing.

Runs: `runs/kd/`; deleted locally on 2026-11-15, its logs, bench results and run configs are archived (the 46 GB of checkpoints and teacher caches were not kept: [archive.md](archive.md)). Reproduce: `kd_cache.py runs/kd/cache_alts_b2 --steps 4882 --B 2 --alts` (and `--onehot`),
`scripts/research_kd/enmix.py` / `wingate.py` for E / Cw, the arms `scripts/research_kd/kd_arm.sh` with
`TOK=4999168 LR=26844 SCHED="sched=wsd warmup_tokens=0 egamma=0.00005"`.

This section and its scripts were written on the branch `kd-next6`, which was never merged; they were brought to main
on 2026-11-15. The trainer changes made on that branch (`peak=`, eval `starts=` / `losses=`) may differ in detail from
main's; the exact code of these runs is `origin/kd-next6`.
