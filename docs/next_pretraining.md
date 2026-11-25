# Design choices for the next pretraining

Changes that would alter the model's function, so they cannot be retrofitted bit for bit onto the current
checkpoints (runs/mix-d768-l12-v3-*), but that measurements so far say are worth deciding before the next pretraining
run. Each entry: the idea, the evidence, the cost, and how to test it. Add to it as results come in.

## Decision (2026-10-20): the attention mechanism stays

The next pretraining keeps the exact integer softmax attention. The base-2 exponent, softmax-free attention and
linear / delta-rule hybrids below are deferred: they change what attention computes (not drop-in like the other
changes here), so testing them together with the tokenizer, head and growth changes would leave too many variables.
For the run after next6, linear (gated delta) heads in place of the local heads are a candidate, gated on a retrofit test
on next6 (below: "Linear local heads, softmax global heads").
Local / global attention keeps the softmax (a mask on the keys). It was measured on pile5, and it is now implemented in the trainer and the
decoders (`window=`, below).

## Base-2 integer softmax exponent (exact single-pass attention): deferred

The attention's integer softmax (tern/intref_hybrid.py `probs`) computes e_j = iexp(S_j − max) and rounds each
probability as p_j = round(e_j · 2^15 / Σ e). An online, single-pass ("FlashAttention") version keeps a running max
and rescales the running sums when the max grows; with iexp that rescale is not exact (iexp(a) · iexp(b) ≠ iexp(a + b)
after rounding), so today the exact streaming version has to recompute the scores in three passes (max, sum, output;
the decoder's `attn=recompute` work). With a **base-2 exponent and scores rounded to integers in the log₂ domain**,
e_j = 2^(S_j − max) for integer S_j, and the online rescale by 2^(m_old − m_new) is an exact bit shift: single-pass
attention with no stored scores becomes bit-exact, in inference and in training (forward without storing the
probabilities, backward recomputing them exactly).
  Correction: the rescale is a right shift of the running sums, which drops low bits that depend on the order the keys
  are processed in, so it is deterministic for one order but not order-independent (a GPU combining partial rows
  would differ). Exact and order-independent needs per-exponent bookkeeping: a count, and a value sum, per power of
  two below the running max (~30 accumulators per query row), which costs much of the gain.

- Evidence: at long context the attention's cost is the softmax and the score buffer, not q·k (batched prefill at
  8000 tokens: attention ≈ 2.7 of 3.5 s, mostly the softmax passes and score traffic; docs/integer_hybrid.md
  "Batched prefill").
- Cost: a coarser exponent (scores quantized to integer log₂ steps, or a fixed number of fractional bits whose table
  multiplications would again need care); needs training from scratch or a fine-tune; the temperature the model can
  express changes.
- Test: train d192 / d384 (the matched-float settings of docs/integer_hybrid.md) with base-2 integer scores against
  the current softmax at 10M tokens; then the streaming kernel's speed.

## Two-trit queries

Quantizing q per head vector like K (levels −4..4) costs 0.002–0.008 nats untrained (docs/integer_hybrid.md "Trit
queries"); trained in, likely ~0. Makes every score a small-int dot product (cheap recomputation, int8 / packed
kernels, multiplication-light hardware). Pure ternary q costs 0.46–1.02 nats untrained: worth a trained test.
Trainable now: `hybrid_int_train qlevels=4` (straight through; kept in RUN/qlevels.npy, read by eval and the
decoders; docs/integer_hybrid.md "Trit queries"). 300 steps of fine-tuning the pile5 model at seq 1024: val 2.4238 → 2.3778 with
qlevels=4 against 2.4147 → 2.3731 without (gap 0.009 → 0.005 nats).

## Softmax-free attention (sigmoid, ReLU / T): deferred

Sigmoid attention (Ramapuram et al. 2024) and ReLU / sequence-length attention (Wortsman et al. 2023) match softmax
when trained in and need no row-wide max / sum, so they stream without recomputation; ReLU / T with T a power of two
is a comparison and a shift. Not a drop-in for trained softmax weights. Test like the base-2 exponent.

Production practice (2025-26, from memory; check before citing): sigmoid / ReLU attention remain research; the
softmax-free layers in released LLMs are linear attention / state-space layers in hybrids that keep some softmax
layers (MiniMax-01, Qwen3-Next's Gated DeltaNet, Kimi Linear, Jamba, Nemotron-H). Also deferred. The linear-layer candidate for the run after next6
is the section "Linear local heads, softmax global heads" below.

## Context length

YaRN extends the current model to 8× its 1024-token window without training at +0.02 / +0.06 / +0.10 nats short
range at 2× / 4× / 8× (docs/long_context.md). Pretraining with a longer window (or a final phase at 4k–8k) would
remove the short-range cost. Both prerequisites are done: the trainer takes windows up to 8192 (`T_MAX`; the dK̂
column sums run exactly in blocks of 1024) with recomputed attention (`attn=recompute`, no stored T² probabilities)
and YaRN tables (`rope=yarn`); docs/integer_hybrid.md, docs/long_context.md.

The plan for runs/next6's long-context phase is in [long_context_phase.md](long_context_phase.md). It covers the
data at 2k / 4k / 8k, a 4k then 8k stage in the last 7.5 % of the decay, memory, wall time, the go / no-go criteria
and the commands.

## Local / global attention

Most layers attend only to the last W tokens (sliding window, e.g. W = 1024), every 3rd or 4th layer attends to the
whole context (Mistral 7B: a 4k window in every layer; Gemma 2: local / global alternating; Gemma 3: 5 local per
global, 1k window; Llama 4: local chunked layers with RoPE, global layers without positions; GPT-OSS: alternating).
Most heads look at the last few dozen tokens, so full attention in every layer is mostly wasted at long context.

- Cost model from the measured trainer speeds (docs/long_context.md: ~4000 / 1920 / 1130 tokens/s at 1024 / 4096 /
  8192): time per token ~0.16 ms + 0.089 ms per 1000 tokens of window (attention ~82 % of the time at 8k). With 3
  global + 9 local layers (W = 1024), estimated: training 8k ~1130 -> ~2400 tokens/s, 32k ~330 -> ~1040; decoding at
  128k ~35 -> ~110 tokens/s; the K/V cache (~18 KB per token today: K and V at a byte per value, 12 layers) at 128k
  ~2.4 -> ~0.6 GB. Training memory barely changes (with `attn=recompute` it is the per-token activations: 5.8 / 8.5
  GB at 4k / 8k, ~25 GB at 32k, more than this 24 GB machine).
- Length: local layers never see a distance above W, so they need no extrapolation; only the global layers need
  YaRN (or no positional encoding there, as Llama 4).
- Integers: a window is a mask on the keys; the exact attention and the integer softmax are unchanged.
- Measured on pile5 (runs/pile5/step_14783, its YaRN tables; no training). Attention mass beyond 1024 tokens back
  (one 3000-token Gutenberg passage, queries at >= 1024, through the inspector's API): layers 1 / 3 / 8 1.3 / 2.9 /
  1.7 %, layers 2 / 5 / 6 / 7 4-7 % (single heads to 21-27 %), layer 4 11 % (heads to 33 %), layers 9 / 10 / 11
  23 / 22 / 11 %; layer 0 spreads its attention evenly over the prefix (its known collapse). Loss with layers or heads
  windowed to the last 1024 keys (`scripts/research/localglobal.py CKPT 4096 6 1024 CONFIGS`: the exact integer forward,
  6 held-out 4096-token book windows; the first 1024 positions are unchanged by construction):

  | local (window 1024) | loss diff | last 1k positions |
  |---|---:|---:|
  | layers 1, 3, 8 | +0.0015 | +0.0025 |
  | layers 1, 2, 3, 5, 7, 8 | +0.0021 | +0.0036 |
  | all but 9, 10, 11 (9 local + 3 global) | +0.0045 | +0.0097 |
  | all but 0, 9, 10, 11 | +0.0051 | +0.0091 |
  | **all but 4, 9, 10, 11 (8 local + 4 global)** | **+0.0023** | +0.0033 |
  | per head: 60 of 96 heads local (the 36 with > 10 % beyond 1024, and layer 0, global) | +0.0013 | +0.0042 |

  Every layout costs < 0.006 nats untrained at 4k, so local / global goes into the next model (layer 0 can be local).
- At 8k (`localglobal.py CKPT 8192 6 1024 CONFIGS yarn=8192`: YaRN tables for 8192 positions, as the long-context
  benchmark; full attention 3.7987):

  | local (window 1024) | loss diff | 6144-8192 |
  |---|---:|---:|
  | all but 4, 9, 10, 11 (8 local + 4 global) | +0.0085 | +0.0191 |
  | all but 9, 10, 11 | +0.0088 | +0.0125 |
  | **per head (60 of 96 local)** | **+0.0038** | +0.0060 |

  The layer layouts' cost roughly quadruples from 4k to 8k (+0.0023 -> +0.0085); the per-head layout stays small, so
  for long-context phases prefer per-head windows (the 36 far-reaching heads global). Untrained: training with the
  windows should shrink these. With the checkpoint's own tables (YaRN to 4096) at 8k, full attention breaks past 4096
  (4.62 overall) while windowed layers do not (-1.46 / -1.56 nats in the last 2k positions for the layer / per-head
  layouts): local layers never see a distance over the window, so they do not need extrapolation.
- Sinks: a plain window drops position 0 (the attention sink) once it falls outside the window, so every local window
  keeps the first token(s) (StreamingLLM). A partial measurement (the spec's windows with S = 1, `localglobal.py ...
  spec=1 sinks=1`, 4k, stopped after 2 of the 6 windows to free the shared machine) points the right way. Over those 2
  windows the sink cut the cost from +0.0030 to +0.0026 for 8 local + 4 global layers and from +0.0025 to +0.0006 for
  the per-head layout. Window 1 alone: +0.0066 → +0.0050 and +0.0043 → +0.0019.
- **What exists** (docs/integer_hybrid.md "Local / global attention"): per-(layer, head) windows plus S sinks, in the
  spec (`tern/intref_hybrid.py` `window_layout`, `Trainer(window=)`, `Decoder(window=)`), the trainer
  (`hybrid_int_train window=1024 global=4,9,10,11`, `local=L.H,..`, `window_heads=FILE`, `sinks=S`, default 1; kept in
  `RUN/window.npy`). It covers every path (CPU, GPU, stored, recomputed, YaRN, mixed=, qlevels, the teacher), and
  causal local heads skip the key tiles outside their window. The decoders (CPU, `dec_attn`, `dn_attn`, `attn_split`,
  the batched prefill, block diffusion) read `window.npy`, as do eval, modelbench, the chat's reference backend and
  grow (new layers copy their source layer's windows, or `--new-window W`). Tested bit for bit against the spec.
  `scripts/research/localglobal.py spec=1` runs the measurement through the spec's windows. With `sinks=0` it reproduces
  the 4k table above exactly: base 3.8232, layers 4, 9, 10, 11 global +0.0023, per head +0.0013. It works with the
  next phases' options together (the two-level head, trit E, qlevels=4, YaRN, mixed=2 with the doubled windows stored
  or recomputed, lr_layers, attn=recompute; the crash reports), and the lens reads `window.npy` too. Measured speed
  (alongside the next6 run, so noisy; docs/integer_hybrid.md "Speed"): a training step at 4 layers is 1.15× / 1.52×
  faster at 4k / 8k with the per-head layout (20 of 32 heads local) and 1.41× / 1.68× with 3 of 4 layers local; a
  decode step at position 8000 of the 12-layer pile5 model 1.21× (per head) / 1.23× (layers). The attention's grids are
  sized to the windows, and under block diffusion's mask local heads skip their out-of-window keys too. On a quiet GPU
  this changed the step by at most 2-3 %, because the windows' gain already matched the attention's cost model
  (docs/integer_hybrid.md "Grids sized to the windows"). Left to do: a ring-buffer cache. The cache still keeps every
  position, so decoding memory is unchanged: 82 MB at 8k, 37 MB with a ring buffer.

### Window size on next6: W = 256 / 512 / 1024 (2026-10-22)

The question: should the next pretraining's long-context phase use a local window of 256 or 512 instead of 1024?
Measured on runs/next6 step_39680 and step_47616 (d768 L12 H8, two-level head, trit E, qlevels=4, YaRN 4096 tables
on base 1024, trained at T = 1024). No training was done. `scripts/research/localwindow.py` runs the checkpoint's own
forward: the two-level loss the trainer reports, the two-trit queries, the YaRN tables, and the spec's windows with
sinks (S = 1, the trainer's default). Integer for integer, it equals `Trainer.forward(window=)` (checked at T = 256,
base and local). It runs on the CPU, nice'd, in one process at ~2-3 GB. Every difference below is the paired mean ±
its standard error over the windows.

- Layouts. "Layers" means layers 4, 9, 10, 11 global and the other 8 local. "Per head" means 60 of the 96 heads local
  and 36 global. The local heads are the 60 with the least attention mass beyond W keys back, measured on 24 train
  long documents at T = 1024 (`localwindow.py mass`; runs/localglobal_next6_mass_*). This is next6's own layout.
  pile5's layout does not carry over. next6's attention reaches much further than pile5's: 70 of 96 heads have
  > 10 % of their mass beyond 256 keys back, and 48 beyond 512. Layer 0 spreads its mass evenly over the prefix, as
  pile5's did, so its 8 heads are always global. The rest of the global heads sit mostly in layers 4, 6, 9 and 10
  (step_47616 at W 512, global heads per layer: 8 0 1 1 4 2 4 1 0 8 5 2).
- At T = 1024 (the training length; 48 random windows of the mixed valid.bin, its loss mask). This is what W would
  cost now if the pretraining switched to local layers before the long phase:

  | local, S = 1 | step_39680 | step_47616 | 512-1024 (47616) |
  |---|---:|---:|---:|
  | layers, W 512 | -0.0000 ± 0.0008 | +0.0006 ± 0.0008 | +0.0010 ± 0.0015 |
  | layers, W 256 | +0.0034 ± 0.0011 | +0.0042 ± 0.0011 | +0.0064 ± 0.0019 |
  | per head, W 512 | -0.0009 ± 0.0007 | -0.0004 ± 0.0006 | -0.0008 ± 0.0012 |
  | per head, W 256 | +0.0024 ± 0.0012 | +0.0027 ± 0.0012 | +0.0050 ± 0.0020 |

  (base 3.6615 / 3.6196). W = 512 costs nothing measurable. W = 256 costs +0.003-0.004 overall and +0.005-0.006 on
  positions 512-1024, about 3 standard errors, and the cost grows from step 39680 to 47616.
- At T = 4096: the first 4097 tokens of held-out documents longer than 4096 tokens (valid_gutenberg / wikipedia / math
  / fineweb-edu / python, round robin), 30 windows at step_39680 and 16 at step_47616. Full attention is untrained
  beyond 1024 positions, and past ~2048 it degrades. Every windowed layout is 0.11-0.15 nats *better* than base
  overall, and 0.22-0.30 better at 2048-4096, because local heads never see a distance the model was not trained on.
  So the difference to base does not show what the window costs. The clean comparison is W against its W = 1024
  twin. The twin has the same global heads (broken the same way), and every distance in its local heads is a
  trained one:

  | local, S = 1, vs the same layout at W 1024 | all (39680) | all (47616) | 1024-2048 (47616) | 2048-4096 (47616) |
  |---|---:|---:|---:|---:|
  | layers, W 512 | +0.0109 ± 0.0012 | +0.0110 ± 0.0018 | +0.0055 ± 0.0024 | +0.0189 ± 0.0034 |
  | layers, W 256 | +0.0262 ± 0.0020 | +0.0282 ± 0.0024 | +0.0130 ± 0.0030 | +0.0470 ± 0.0047 |
  | per head, W 512 | -0.0001 ± 0.0007 | +0.0020 ± 0.0012 | +0.0004 ± 0.0019 | +0.0038 ± 0.0021 |
  | per head, W 256 | +0.0020 ± 0.0015 | +0.0001 ± 0.0011 | +0.0048 ± 0.0029 | -0.0034 ± 0.0018 |

  (The per-head W 256 layout picks its 60 heads by the mass beyond 256, so it is a different head set from W 512 /
  1024, which both use the mass beyond 512.) With 8 whole layers local, shrinking the window costs real loss, and the
  cost grows with position: +0.011 at W 512 and +0.027 at W 256, twice that at 2-4k. Those layers hold heads that
  read far back. With only the near-sighted heads local, W 512 costs at most +0.002 and W 256 is within noise
  overall. Positions 0-1024 still pay +0.002 at W 256 (layers: +0.005).
- At T = 8192 (step_47616, YaRN tables for 8192 positions, as in the earlier 8k measurement; 10 windows; base 3.8302,
  and every windowed layout is 0.16-0.22 better): against the W = 1024 twin, layers cost +0.018 ± 0.002 at W 512
  (+0.032 at 4-8k) and +0.040 ± 0.006 at W 256 (+0.064). Per head costs +0.0025 ± 0.0018 at W 512 (+0.005 at 4-8k)
  and +0.002 ± 0.003 at W 256. The pattern matches 4k: the layer layout's cost of a smaller W keeps growing with
  length, and the per-head layout's stays near zero.
- Sinks (step_39680, T = 4096, 16 windows, W 512, vs S = 1): S = 0 gives -0.005 ± 0.001 for layers and -0.003 ±
  0.001 per head. S = 4 gives +0.015 ± 0.003 and +0.011 ± 0.003. At this length, sinks are keys at distances up to
  4096, which the model was never trained on. That makes this sink result untrustworthy, and it does not show that
  sinks hurt after a long phase. At 0-1024 (trained distances), S = 4 is slightly better: -0.002 ± 0.001. Keep the
  default S = 1, which the trainer trains with.
- Cost side. Long-context decoding is dominated by the global heads, not by W. Per head: the K/V cache and the
  attention per token, relative to full attention at context C, are (36 C + 60 min(W, C)) / (96 C). At 8k that is
  45 / 41 / 40 % for W = 1024 / 512 / 256; at 32k it is 39 / 38.5 / 38 %. For the layer layout: (4 C + 8 W) / 12 C,
  42 / 38 / 35 % at 8k. Going from 1024 to 512 saves ~4 % of the cache at 8k and <1 % at 32k. Going to 256 saves
  another ~1-2 %.
- **Recommendation: W = 512 with the per-head layout** (next6's 36 far-reaching heads global, `window_heads=FILE`
  from `localwindow.py mass` at the end of the short phase), S = 1. It is free at 1k and costs ≤ 0.002 at 4k
  untrained, and training the long phase with it should close that. Do not go to 256: it costs +0.003 at the training
  length now, and +0.03 with whole layers local, for 1-2 % of cache. With the layer layout (layers 4, 9, 10, 11 global),
  keep W = 1024: 512 already costs +0.011 at 4k (+0.019 at 2-4k). Caveat: these are untrained measurements, and
  attention past 1024 is untrained in every layout. The long phase itself (or a short fine-tune at 4k with each W)
  is the real test.

Reproduce (each run capped, nice'd, sequential):

```sh
L=scripts/research/localwindow.py; R=runs/next6/step_47616; M=runs/localglobal_next6_mass_step_47616_T1024.json
uv run python $L mass $R 1024 24
uv run python $L loss $R 1024 48 base,lay256,lay512,head256,head512 src=mix mass=$M --check
uv run python $L loss $R 4096 16 base,lay256,lay512,lay1024,head256,head512,head1024 src=long mass=$M
uv run python $L loss runs/next6/step_39680 4096 16 base,lay512,lay512s0,lay512s4,head512,head512s0,head512s4 \
    mass=runs/localglobal_next6_mass_step_39680_T1024.json tag=step_39680_T4096_long_sinks
uv run python $L table runs/localglobal_next6_*_T4096_long.json
```

### How many global heads: 8 of 96 (retrofit on next6-l8, 2026-10-28)

The question: how few global heads can the next pretrain keep without losing long-context retrieval? At 256k the
prefill's cost is ~90 % the global heads'. Full write-up: docs/globalheads.md. The setup: from
runs/next6-l8/step_03973 (36 global, 60 local W 512), switch the layout and train 4.2M tokens at 8192 × 1 with L8's
options and data mix; then the 8k / 1k loss, loss by position on books, and pass key / mqar at 8192.

- **Choose by ablation, not by attention distance.** A far-copy score (attention on the earlier continuation of the
  current bigram, ≥ 512 back) finds six retrieval heads: 9.4, 9.5, 9.6, 10.1, 10.2, 10.4. Single-head ablation at 8k
  finds two more that matter as much: 4.6 (the largest single cost, +0.054 nats at positions ≥ 4k, +0.073 on far-copy
  targets) and 2.2. Neither of them copies. The other 28 heads, layer 0's eight uniform averagers included, cost
  nothing one at a time. The 36 were chosen by mass beyond 512 keys, which mostly measures uniform heads.
- **8 heads by ablation (G8a: 2.2, 4.6, 9.4, 9.5, 9.6, 10.1, 10.2, 10.4) match the 36-head control** after training:
  8k loss 3.0284 vs 3.0277, books +0.003 ± 0.003, 1k 3.1087 vs 3.1096, pass key 89.9 vs 90.9 %, mqar 73.7 vs 73.7 %.
  Zero-shot it already costs only +0.008. The six copy heads alone (G6c) cost +0.012 after training, with pass keys
  7k back at 52 vs 73 %. 12 and 18 heads by copy score, and all of layers 9-10 (16 heads), land between: +0.007 to
  +0.012. They miss 4.6 / 2.2.
- **Cost:** prefill MACs per token at 256k ~1000M → ~300M (3.3×; ~12 instead of ~40 min per 262144-token window on
  the M4 Pro). The global K / V cache shrinks to 8 / 36. 8k training throughput: 1,993 → 3,144 tok/s.
- **A smaller QK dimension or GQA for the global heads** (analysis only, docs/globalheads.md): with 8 global heads,
  d_qk 96 → 32 would add ~1.25× at 256k, at the cost of new kernel variants in every attention path. GQA does not
  reduce prefill MACs (~1.0×); it only shrinks the cache and speeds long decode. Neither is worth it before the head
  count is cut, and the cut alone gives 3.3×.
- **Recommendation for the next pretrain:** start it from step_03973 with `window_heads=` G8a's layout
  (runs/globalheads/layouts/G8a.npy, W 512, S 1). Measure it again at the next long-context stage (32k with YaRN),
  since retrieval at 32k+ may use the heads differently. If a margin is wanted, add the next heads by ablation (9.6
  is already in; then 10.5, 10.0, 10.7, 9.0) rather than by copy score or by whole layers.

### lr rewarm on continuation (2026-10-30): the +0.05 was trit E's rate, not the lr

Every arm of the global-heads study paid ~+0.05 nats from continuing next6-l8 (G8a: 8k 2.9823 zero-shot → 3.0284
trained). The cause is how the trainer scales trit E's update: E's η and γ are multiplied by lr_step / `lr=`
(`HM.set_etrit`'s lrpeak, `efrac`), so `lr=` must be the run's peak, as next6 and L8 had it (`lr=268435`, E at
0.156 → 0.100 of its η / γ through L8). The study gave `lr=41959` (its step-1 lr) with `lr_min=0.64`, so E's update
ran at 1.00 → 0.64: 6.4× L8's rate, for the same model lr. That alone costs the 0.05.

Arms (scripts/prelaunch/arms.sh; outputs in runs/prelaunch/): the study's G8a command (layout G8a, 512 steps of
8192 × 1, its data windows, from_opt=1) with only the schedule changed; every new arm gives `lr=268435`, next6's
peak, and shapes the step lrs with `decay_tokens=` (`warmup_tokens=0`, lr_min 0.1), so E runs at L8's rate. The study's
G8a arm reproduces exactly with this branch's binaries (10 steps' losses and its evaluations: `arms.sh check`).
Columns as in docs/globalheads.md; tok/s is the 8k training throughput.

| arm | step lr (Q32), start → end | E's factor | 8k mix | 8k books | 1k mix | books 6-8k | Δ books vs G8a | pass key | mqar | trainer val (end) | tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step_03973, G8a zero-shot | — | — | 2.9823 | 4.0319 | 3.0584 | 3.7144 | | 91.9 % | 65.7 % | (L8: 3.1120) | |
| G8a (the study) | 41929 → 26853 | 1.00 → 0.64 | 3.0284 | 4.0923 | 3.1087 | 3.7757 | 0 | 89.9 % | 73.7 % | 3.1688 | 3,138 |
| rw-epk (same lrs) | 41934 → 26845 | 0.156 → 0.100 | 2.9818 | 4.0253 | 3.0613 | 3.7058 | −0.0667 ± 0.0044 | 89.9 % | 67.7 % | 3.1177 | 3,151 |
| **rw-end** (L8's end) | 28794 → 26845 | 0.107 → 0.100 | **2.9802** | **4.0234** | **3.0599** | 3.7056 | −0.0691 ± 0.0045 | 89.9 % | 69.7 % | **3.1158** | 3,150 |
| rw-2x (2× L8's end) | 53690 → 26845 | 0.200 → 0.100 | 2.9823 | 4.0289 | 3.0617 | 3.7131 | −0.0637 ± 0.0045 | 93.9 % | 76.8 % | 3.1183 | 3,135 |

- **With E at its proper rate the restart costs nothing**: rw-epk, at the study's own step lrs, lands at the
  zero-shot checkpoint's loss (8k 2.9818 vs 2.9823, 1k 3.0613 vs 3.0584) instead of +0.046; the trainer's val is
  3.118-3.122 from the first eval on (L8 ended at 3.112), against the study's 3.17-3.20.
- **The model lr's level barely matters in this range.** Continuing at L8's end lr (rw-end) is the best on loss, but
  only by 0.0016-0.0021 against 1.56× (rw-epk) and 2× (rw-2x) of it. Pass key and mqar are within their noise (99
  items: ~3 / ~4.5 points of standard error); rw-2x is the highest on both (and its pass-key nll 0.56 vs 0.85-0.89).
- The study's layout comparison stays valid: all its arms, the G36 control included, had the same 6.4× E rate.
- **Recommendation:** the next pretrain gives `lr=` as the true peak, not the first step's lr: keep `lr=268435`
  (next6's peak, the scale E's η / γ were tuned at) and shape the start with `decay_tokens=` / `lr_min=` or a
  schedule of its own, or retune `egamma=` / `etau=` explicitly if lr= changes. With that, start it anywhere
  between L8's end lr (26845) and 2× it (~54k) at no measurable loss cost after 4M tokens; no warmup is needed
  (`warmup_tokens=0` at these lrs). Continuing at the end lr costs least right after continuation; a higher
  stable lr (2×) costs +0.002 here and is the room a long pretrain has to learn more. Not tested: a peak above
  2× the end lr, and a warmup from 0 (a wsd warmup ramps to `lr=` itself, so with lr= = the peak it would rewarm to
  268435, which this experiment did not want).

## Linear local heads, softmax global heads (candidate for the run after next6, 2026-10-26)

**Proposal.** In the run after next6, the heads that local / global attention makes local (next6's 60 of 96 heads,
window W = 512) become **gated delta rule heads**: linear attention with a fixed state per head (docs/linear_attention.md).
The 36 far-reaching global heads keep the exact integer softmax. The linear heads get ternary q, k codes and a decay
gate, a short convolution and an output gate. Not decided: it waits on the retrofit test below and on trainer support.

**The evidence** (docs/linear_attention.md; small and synthetic: d64-d128, 1-4 layers, float JAX on a CPU, 1-2 seeds):

- **Per token, linear heads are competitive at short context.** On a 4-layer TinyStories LM (256-token context, 6.1M
  tokens) the gated delta rule reached val loss 2.564 / 2.554 against softmax attention's 2.708 / 2.704 (two seeds
  each; seed spread 0.01). The plain delta rule: 2.685.
- **Exact recall is where they lose.** Associative recall (MQAR) at 256 pairs: softmax 1.000. A 32-wide linear state
  reaches 0.42, and 0.95 with triadic ternary keys (k = kx ⊗ ky) at 8,192 numbers per head. The global heads exist for
  this job, so they stay softmax.
- **Ternary keys are cheap.** They cost +0.09 nats on the LM. With ternary keys the state update is additions of rows
  plus per-token scalars. Ternary values cost +0.4, so values stay at the cache's precision (qlevels).
- **The integer version loses nothing.** A Q24 state with α and β in Q16 gives the same LM loss (to 1e-4) and the same
  recall as float. It runs in tern (examples/linear_attn_int.tern), bit-exact against linear/intref.py. Decode cost is
  flat in context: 68 / 73 / 76 µs per token at 1k / 4k / 16k, compiled on x86.
- **Softmax and linear can share weights.** A `dual` layer runs either mode on the same q, k, v, wo. Training both
  modes every step costs 0.03 nats per mode against separately trained models. Random per-layer modes make mixed
  softmax / linear stacks work (2.65 with one softmax layer among three linear). So the linear heads can start from
  trained softmax weights.

**Reasoning: why the local heads in particular.**

- They are the heads that already do without the far past. A windowed head drops everything older than W tokens; a
  gated delta head keeps a decaying, fixed-size summary of all of it. It has the same recency bias, but no hard cutoff.
- This is the layout of the released hybrids: Qwen3-Next and Kimi Linear use about 3 linear layers per softmax layer,
  with gated delta rules. next6's per-head layout (60 local : 36 global) is close to that ratio, chosen by measured
  attention mass rather than fixed.
- Positions: like local heads, linear heads need no long-range positional extrapolation. Only the global heads need
  YaRN, as now.
- Integers: the update needs no softmax, no iexp and no row-wide max or sum. With trit keys the integer arithmetic is
  simpler than the softmax path it replaces.

**What it does not buy, and the costs.**

- **Little cache memory beyond windowing.** Per head, relative to full attention at context C: windowed (36 C + 60 W)
  / 96 C = 41 % at 8k and 38.5 % at 32k for W = 512. Linear local heads give 36 / 96 = 37.5 % plus a constant state. The
  window already captured most of the saving. The gains are quality (no cutoff) and simplicity (no ring buffer, a
  constant per-token cost in those heads), not memory.
- **Scale risk.** Linear layers are known to lose ground on long-context retrieval and at larger scale. The small-scale
  win above may not hold at d768, 12 layers and 1k-8k context.
- **Training cost.** The parallel training form is O(T²) like attention, plus a triangular solve. Long windows need the
  chunkwise form (triadic/train_memory.py's `chunked_delta`, with the gate). Training both modes of `dual` layers would
  double the attention cost, and attention is ~82 % of the time at 8k, so only the local heads should be linear or dual.
- **One more change to a run that already has many.** The reason linear layers were deferred still applies. This is
  why the plan starts with a retrofit, not a new pretraining.

**Plan, cheapest first.**

1. **Retrofit test on next6 (no pretraining).** Turn next6's 60 local heads into gated delta heads that start from their
   own q, k, v, wo, as the `dual` experiment does (published conversions such as LoLCATs and SUPRA do the same). The
   new parameters are β, the gate, the convolution and the output gate. Fine-tune briefly on the pile with both modes
   or with the linear mode only. Measure:
   - loss at 1k and 4k against next6 with W = 512 windows (scripts/research/localwindow.py, same windows);
   - passkey and MQAR recall at 4k-8k (the trimem harness, docs/trimem.md);
   - decode speed per token.

   Go if the linear heads match or beat the W = 512 windows within ~0.01 nats and recall holds.
2. **Integer trainer support.** The gated delta head's forward and backward in the integer trainer (spec in
   tern/intref_hybrid.py, tensor code, GPU kernels), the chunkwise form for 4k-8k windows, and the decoders' fixed
   state in place of the local heads' cache. The tern forward and the integer spec exist; the backward does not.
   Estimate: agent-days.
3. **Decide for the run after next6.** Per-head layout from `localwindow.py mass`: local → gated delta (ternary keys),
   global → softmax. Optionally `dual` local heads, so one checkpoint can still run them as windowed softmax if the
   linear mode disappoints.

## LFM3's per-head gate and global-head positions (2026-10-28: built; retrofit A/B 2026-10-30: no win)

Liquid AI's LFM3 changes two things in attention that are cheap for us: **a per-head sigmoid output gate** (gate =
sigmoid(gate_proj(h)) per head, gate_proj: hidden → num_heads without bias, multiplied into each head's output before
o_proj) and **partial RoPE on the global layers** (the highest-frequency half of the pairs rotated with θ = 10^6, the
rest unrotated: zero-tail inverse frequencies; the sliding-window layers keep full RoPE).

**Proxy evidence** (float JAX proxy `lfm3/lm.py`, 2M parameters, next6's kind of layout: swa,swa,glob,swa,swa,glob,swa,
glob, trained at 256 tokens, evaluated to 8192; `lfm3/results/c_full.txt`, `c_gate.txt`, `c_nope.txt`, `c_partial.txt`):

| arm | val at 256 | loss at 8192, plain tables | loss at 8192, YaRN |
|---|---:|---:|---:|
| full RoPE (baseline) | 4.522 | 4.652 | 4.531 |
| **per-head output gate** | **4.484** | 4.503 | **4.481** |
| NoPE on the global layers | 4.526 | **4.463** | — |
| partial RoPE (LFM3: half, θ 10^6) | 4.542 | 4.633 | 4.556 |

- The gate was the best arm at the trained length in two runs (val 4.485 vs 4.528 full RoPE) and at 8192.
- NoPE on the global layers kept the loss flattest out to 32× (4.48 → 4.46 by position bucket, against full RoPE's
  4.51 → 4.68 with the plain tables).
- Partial RoPE behaved like full RoPE.
- On the real next6-l8 model no head parks more than 20 % of its attention on token 0
  (`scripts/research/sinkmass.py`). So the gate's value would be its general modelling gain, not removing sinks.

**What exists** (docs/integer_hybrid.md "LFM3's options"): both options in the spec, the tern trainer (CPU tensor code
and gpu kernels, the kernels tested in simulation), the decoders, and the files. Both are off by default; every existing
run computes the same integers (tests/test_lfm3_arch.py, and the next6-l8 fingerprint in tests/test_longctx.py).

- `rope_glob=full|partial|none rope_glob_theta=N`: the heads with window 0 in the layout get tables of their own.
  `partial` rotates the first DH/4 pairs with base N and leaves the rest as the identity. `none` is NoPE. YaRN applies
  to the rotated pairs; q's temperature applies only under `full`. A run keeps it in `RUN/rope_glob.npy`.
- `gate=1`: a matrix `L.g` (H × D) per layer, z = lin(h, L.g), m = 2σ(z) in Q15 (m(0) = 2^15 exactly), and O_h ←
  rshr(O_h·m_h, 15) before o's quantization. It is recorded as cfg.npy's 14th entry (after NE, the experts of moe/). Zero-initialized, a gated model
  starts as the ungated one bit for bit. `from=CKPT gate=1` on an ungated checkpoint adds zero gates (the retrofit).

**Cost.** The gate adds H·D parameters per layer (6144 at d768 H8: 74k for 12 layers, nothing next to the 1.8M of a
layer's W_qkv). Its compute is one N×D×H GEMM forward and two backward per layer, H/(3D) ≈ 0.35 % of W_qkv's, plus
elementwise passes over O. `rope_glob` adds no parameters and does the same rotation work. Its tables cost one more
table set: 2T rows on the GPU, and the CPU's (T, D) cos / sin tables twice.

**The A/B to run on the Mac** (TERN_DEVICE=gpu, the compiled trainer):

```sh
uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
B=./build/hybrid_int_train
```

1. **From scratch, four arms** (d384, 8 layers, 6 heads, ~10M tokens at 1024, the proxy's layout: layers 2, 5, 7 global,
   the others local with W = 256 and one sink). The arms differ only in the last options:

   ```sh
   COMMON="data=data/next-small vocab=177147 head=two groups=data/next/groups.npy dim=384 layers=8 heads=6 ffn_dk=40 \
       kvq=4 qlevels=4 seq=1024 batch=8 tokens=10000000 window=256 global=2,5,7 sinks=1 attn=recompute seed=1"
   $B train runs/lfm3ab-base    $COMMON
   $B train runs/lfm3ab-gate    $COMMON gate=1
   $B train runs/lfm3ab-nope    $COMMON rope_glob=none
   $B train runs/lfm3ab-partial $COMMON rope_glob=partial rope_glob_theta=1000000
   ```

   (`dim=192 heads=3` halves the cost if the machine is busy.) Read the val loss from each run's `log.txt` (`val`
   lines) and from `$B eval runs/lfm3ab-ARM/step_NNNNN data=data/next-small`. Then measure long context at 4-16× the
   trained length: loss by position and passkey, with the plain tables and with YaRN (the run's rope_glob.npy and
   gates are read):

   ```sh
   for A in base gate nope partial; do
     S=$(ls -d runs/lfm3ab-$A/step_* | tail -1)
     for T in 4096 8192 16384; do
       uv run python scripts/research/ctx256k.py $S $T out=runs/lfm3ab/${A}_T${T}_plain.json
       uv run python scripts/research/ctx256k.py $S $T yarn=$T out=runs/lfm3ab/${A}_T${T}_yarn.json
     done
   done
   ```

   The proxy's prediction: gate best at 1024 and at length; nope flattest past the trained length without YaRN;
   partial ≈ base. Decide on the gate by the val loss at 1024 and the long-context buckets. Decide on NoPE / partial by
   the long-context buckets and passkey at 8-16×, against their val cost at 1024.

2. **The retrofit on next6-l8** (no pretraining): a short 8K fine-tune with zero gates added, against the same fine-tune
   without them. It uses the L8 stage's options (docs/long_context_phase.md), from the final L8 checkpoint
   (`runs/next6-l8/step_03973`; the slim `next6-l8-final` unpacked works too, without `from_opt=1`):

   ```sh
   L8="head=two groups=runs/next6/groups.npy etrit=1 egamma=0.0005 etau=0.05 efrac=5 elr=0 qlevels=4 \
       data=data/next-pile starts=data/next-pile/longctx_l8_starts.npy seq=8192 batch=1 attn=recompute \
       rope=yarn yarn=8192 yarn_base=1024 window_heads=runs/longctx/window_heads_next6_W512.npy sinks=1 \
       mixed=4 dlen=4096 dblock=16 mask_id=8 tokens=4000000 lr=134218 sched=wsd decay=0.2 ckpt_every=61 seed=71"
   $B train runs/next6-l8-ft-gate   from=runs/next6-l8/step_03973 from_opt=1 gate=1 $L8
   $B train runs/next6-l8-ft-nogate from=runs/next6-l8/step_03973 from_opt=1 $L8
   ```

   Step 1's loss is identical in the two runs (zero gates; "no output gates, zero gates" is printed). Compare their
   val curves at 8K (`log.txt`). Compare the final checkpoints with `ctx256k.py STEP 8192` / `16384` / `32768`
   (loss by position, passkey) and with `bench.run` (modelbench + chat checks). If the gated fine-tune is better by more
   than the run-to-run noise (two seeds each: seed=71, 72), add `gate=1` to the next pretraining. A from-scratch win
   with an ungated retrofit tie would argue the same.

**Retrofit A/B on next6-l8 with the G8a layout (2026-10-30, one seed).** Arm `g8a-gate` is the global-heads study's G8a
arm (docs/globalheads.md: from step_03973, `window_heads=` G8a, 512 steps of 8192 × 1, its data windows, seed 63)
plus `gate=1` (zero gates added: "no output gates, zero gates (the ungated model exactly)"). The ungated arm is the
study's G8a itself, reused: this branch's trainer reproduces its losses bit for bit and its evaluations exactly
(`scripts/prelaunch/arms.sh check`). Same evaluations as the study.

| arm | 8k mix | 8k books | 1k mix | books 6-8k | Δ books vs G8a | pass key | pk 10/50/90 | mqar | pk nll | trainer val (end) | tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G8a (no gate) | 3.0284 | 4.0923 | 3.1087 | 3.7757 | 0 | 89.9 % | 76/97/97 | 73.7 % | 1.021 | 3.1688 | 3,138 |
| g8a-gate | 3.0297 | 4.0888 | 3.1119 | 3.7760 | −0.0023 ± 0.0020 | 85.9 % | 61/100/97 | 60.6 % | 0.966 | 3.1698 | 3,050 |

- **No win.** The loss ties (+0.0013 at 8k, +0.003 at 1k, books −0.002 ± 0.002, trainer val +0.001); recall is
  lower with the gate: mqar −13 points (~3 standard errors at 99 items), pass key −4 (the depth-10 keys, ~7.4k back).
  The gate costs 2.8 % of 8k training throughput.
- Both arms ran under the study's schedule, whose trit E rate is 6.4× L8's (see "lr rewarm on continuation"); it is
  an A/B at equal conditions, but not at the next pretrain's.
- **Recommendation:** do not add `gate=1` to the next pretrain as a retrofit. 4M tokens may be too few for zero gates
  to learn anything useful; the proxy's gain was from scratch. The from-scratch A/B (step 1 above) is the remaining
  test that could change this; a second seed of the retrofit would only firm up the recall drop.

## Sparse gate on the FFN codes (privileged basis; A/B 2026-10-27; dropped after the blind audit, 2026-10-30)

**Idea.** Gate the triadic FFN's codes per coordinate, so that the raw code coordinates become a privileged basis:
keep the K largest |p| of each code half (top-k) or the positive ones (ReLU), zero the rest. Implemented as a trainer
option, off by default (bit for bit today's integers when off).

**Motivation** (docs/recursive_generalization.md, PR #162, on runs/next6/step_317449). The FFN computes x = l2norm(P_x h),
y = l2norm(P_y h), out = √D0 C (x ⊗ y). The l2norm is rotation-invariant and the cube is bilinear, so rotations x → R x,
y → S y with C → C (Rᵀ ⊗ Sᵀ) give the same function: nothing makes the raw coordinates special. Measured:

- Judge-free proxy (share of a unit's top 100 contexts taken by its most common token / effective tokens): raw
  coordinates 0.20 / 31, 0.16 / 40, 0.15 / 47 at layers 2 / 6 / 10; random directions in the same halves 0.20 / 33,
  0.17 / 39, 0.14 / 45. A raw coordinate is exactly as token-selective as a random direction.
- Blind simulation (Goodfire-comparable protocol): raw codes 10% one main job / 0% related / 25% unrelated / 65%
  unexplained. TopK SAE features (640 latents, k 8) on the same codes: 87% / 3% / 3% / 8%.

So the code space holds clean directions, but not along its coordinates. A per-coordinate nonlinearity breaks the
rotation symmetry, as ReLU / GELU do in a standard MLP. The hope is that the raw coordinates then become as clean as
the SAE features, at little or no loss cost.

**Variants** (`codegate=topk:K | relu | poly:A | leaky`, `codegate_pos=post | pre`, `codegate_ramp=TOKENS`; kept in
RUN/codegate.npy as [mode, K, pos], with a ramp [mode, K, pos, U, R, t0]).
Implemented in tern/intref_hybrid.py `gated_codes` / `codes_bwd`, the CPU tensor code and the GPU kernels `cgate` /
`zero_where8` / `zero_where32` in examples/hybrid_int_model.tern and hybrid_int_kernels.tern. Tests:
tests/test_hybrid_codegate.py.

- **post**: the codes as today, with the l2norm over the whole half, then c8 := 0 off the kept coordinates. The kept
  codes keep their unit, so a code's norm is ≤ 1 and varies with how much mass the gate drops.
- **pre**: p := 0 off the kept coordinates, then the l2norm over the kept ones. The codes stay unit vectors.
- **topk:K**: K of F per half (ties in index order, as tern's `topk`). The sparsity is fixed, and no unit can die
  for good: the top K are always kept, though a coordinate can be rarely chosen.
- **relu**: p > 0. The sparsity is learned and a coordinate can die. pre-ReLU is the closest to a standard MLP.
- Backward: the gradient goes only through the kept coordinates, as read from the tape. post: dc := 0 where c8 = 0,
  before the l2norm's backward; pre: dp := 0 where the gated p = 0, after it. That is the exact derivative of the gate
  as a fixed mask. A kept coordinate whose c8 rounds to 0 passes no gradient either.
- The pair code x ⊗ y keeps its K² (top-k) nonzero pairs. At K = 20 the cube's input is 6% dense, so the sparse cube
  (docs/integer_hybrid.md "Sparse pairs") with a zero threshold would skip 94% of the pairs exactly.

**Polynomial gate** (`codegate=poly:A`, default A = 0.5, position pre unless `codegate_pos=post`; [3, round(256 A), pos]).
g(p) = p + a p² / s per coordinate, s = n₀ / √F the half's RMS (n₀ = the half's l2 norm, the one the codes take).
Like relu pre it is a per-coordinate nonlinearity, so it breaks the rotation symmetry. But it is a degree-2
polynomial: one ciphertext product under CKKS, exact if the model is trained with it, where a ReLU-style comparison
costs ~10 levels (examples/fhe_cost.tern `ffn_act=poly2` / `relu`).

- **Why s = the RMS.** g is homogeneous, g(λp) = λ g(p), so a means the same at every magnitude of p. Without a
  scale the model could switch the gate off by shrinking p (the l2norm hides the scale), and a would change meaning
  as p's scale drifts. Two other scales were considered. The absmax would need a max, which is a comparison under
  encryption. The l2 norm itself would make the term a p²/n₀ ≈ a/√F ≈ 0.06 a of p at a typical coordinate, nearly
  linear. With the RMS, a is the curvature at a typical coordinate: at |p| = s the quadratic term is a times the
  linear one. s costs nothing new: n₀ is the norm the codes compute.
- **Why a = 0.5.** g′(p) = 1 + 2a p / s, so a = 0.5 is the largest a for which g is monotone down to p = −s (it has its
  minimum −s/2 there). The fold below −1 RMS covers ~16% of a Gaussian coordinate. GELU's 2nd-order Taylor x/2 +
  x²/√(2π) has the same shape at a ≈ 0.8. Larger a folds more of the negative side back up; smaller a is closer to
  linear.
- **pre**: the codes of g (their own l2norm). **post**: the codes are g / n₀ = c + a√F c², with c = p / n₀ the unit
  code. That is not a unit vector: c8 / ac are taken of g over the raw norm.
- **Integers** (tern/intref_hybrid.py `poly_g`, `codes_n0`, `poly_bwd`). c = p / n₀ in Q28 (as the l2norm's backward
  has it), t = a√F c in Q20 (kf = A8 isqrt(F << 32), Q24), g = clamp(p + rshr(p t, 20), P_MAX). |A8| ≤ 2048 (|a| ≤ 8)
  keeps every product below 2⁶².
- **Backward**, exact through s. post: dc (1 + 2t), then the l2norm's backward at p. pre: after the l2norm's backward
  at g, dp_j = dg_j (1 + 2t_j) − t_j Σ_i dg_i c_i² (the second term is s's dependence on p). Under the CPU tensor
  code and the GPU kernels `cpoly` / `pcodes` / `dpoly`. pre keeps the raw p of each layer for the backward
  (Ctx.PP, made only for a poly pre run: N × 2F int32 per layer).
- **Encrypted cost, honestly.** The 1 level counts g itself. A scale-free g also needs 1/n₀ before the activation,
  so the codes' inverse square root moves onto the critical path; without a gate it runs beside the pair code. A
  fixed-scale x + a x² (fhe_cost's poly2) avoids that, but then it needs the mlp RMSNorm back to fix p's scale:
  about the same depth. post then costs ~1 level on top of the l2norm the codes have anyway. pre needs a second
  normalization of g.

**Retrofit: the gate switched on in a trained model** (the next pretraining continues next6 with from=).

- **leaky** (`codegate=leaky`, pre only; [4, 0, 1]): g = p where p > 0, (1 − τ) p where p ≤ 0. Backward: dg where
  g > 0, (1 − τ) dg else. τ = 1 is relu pre bit for bit (tests/test_hybrid_codegate.py).
- **The strength U** (Q16, the record's 4th entry). It scales poly's a (kf := rshr(kf U, 16)) and is leaky's τ.
  U = 0 is no gate, bit for bit (forward, backward, saturation counts); U = 2^16 is the gate itself.
- **codegate_ramp=TOKENS** (poly or leaky). U goes linearly from 0 to 2^16 over R = ⌈TOKENS / (B T)⌉ steps from the
  step t0 where the ramp was given: U(t) = 2^16 min(max(t − t0 − 1, 0), R) // R at step t, so the first step is the
  ungated model's.
  - Kept in RUN/codegate.npy as [mode, K, pos, 65536, R, t0]. Every checkpoint gets its own codegate.npy with its
    step's U, which is what eval, the decoders (CPU, reference) and proxy.py read.
  - A resume or branch keeps R and t0 (giving codegate_ramp= again with the same R keeps t0). from= drops a kept ramp
    (its steps belong to another run) unless codegate_ramp= is given.
  - Without a ramp the record stays [mode, K, pos].
- Retrofit arms (runs/codegate_retrofit.sh, from runs/codegate-ab/base/step_14649): `polyramp` = `codegate=poly
  codegate_ramp=4000000`, `leakyramp` = `codegate=leaky codegate_ramp=4000000` (977 steps of 16 × 256).

**Risks.**

- Loss cost. Each half has 80 coordinates; top-k 20 keeps 25% of them and 6% of the pairs.
- Dead coordinates under relu.
- With post, the codes' norm varies: the cube sees x ⊗ y with |x|, |y| ≤ 1, a second gain the model must learn
  around. With pre, the l2norm amplifies the kept coordinates when the gate drops most of the mass.
- top-k's ranking is discontinuous: the straight-through mask ignores the ranking change, and the integer trainer's
  quantized gradients could make it noisy.
- Support. The GPU decoder (hybrid_int_gen / modelbench on Metal: the fused dn_cube / dn_pairs kernels) does not gate
  yet and refuses a gated model. The CPU decoder, the reference decoder (chat's numpy backend), eval, acts / splice and
  the trainer's GPU path do gate.

**A/B plan** (scripts/research_codegate/ab.sh; measures in proxy.py).

- Four arms from scratch on data/next-pile with the two-level head (data/next/groups.npy): base, topk:40 post,
  topk:20 post, relu pre. A fifth arm, `poly` (codegate=poly:0.5, pre), runs by name: `ab.sh poly`.
- Model: d384, 6 layers, 6 heads, F 80 (next6's F). Batch 16 × 256 tokens, 60M tokens per arm, cos schedule, seed 1:
  the same data order in every arm.
- Measured per arm:
  - the val loss (the trainer's eval, 2M tokens);
  - the mean kept fraction and the dead coordinates (nonzero at < 0.1% of the positions);
  - the judge-free proxy above, raw coordinates against random directions, on 2,000 held-out 64-token windows of
    next-pile's valid.bin (every layer).
- Go if a gated arm costs ≤ ~0.02 nats of val loss and its raw coordinates are clearly more selective than random
  directions (top-1 share up by ≥ 0.05, or the share of units ≥ 0.5 doubled). Then run the blind simulation of PR #162
  on that arm's raw coordinates, and on base's SAE features as the reference.
- No-go if every arm's raw coordinates still tie random directions: then the basis is not privileged even with a
  gate, and the SAE stays the unit of interpretation.
- The CPU smoke (SMOKE=1: d64, 2 layers, F 80, 20 steps) trains every arm (poly too: val 10.04 at 20 steps).

**Blind audit of the retrofit (2026-10-30): drop the gate.** Raw code coordinates of `polyramp` against `none` (both
runs/codegate-retro/ARM/step_04883: 20M tokens on from runs/codegate-ab/base/step_14649), judged under PR #162's v2
protocol (docs/recursive_generalization.md "Follow-up": 20 top contexts on split A, labelled jobs, the 16 / 20 and 3 / 20
thresholds, blind token-level simulation of 8 split-B snippets, detection AUROC < 0.75 counted unexplained).
`scripts/research_codegate/audit.py` (the integer forward of proxy.py, gate included; 4096 windows of next-pile
valid.bin, the document split, 2761 A / 1108 B windows): 16 units per arm at each of layers 1 / 3 / 5 of 6 (the spread
of the earlier audit's 2 / 6 / 10 of 12), a uniform draw of (coordinate, pole) among the poles active in ≥ 20 A and B
windows, all 96 shuffled together and renamed U000..U095. The judge (the agent, by hand, as in PR #162) saw only the
names, the tokens and activations as a share of each unit's maximum; the explanations (`audit_explanations.py`) and the
predictions (`audit_pred.txt`) were committed before the key and the arm map (runs/codegate-audit/) were read.

| arm | val loss | n | one main job | two+ related jobs | unrelated jobs | unexplained | sim. corr | sim. AUROC | fails sim. |
|---|---|---|---|---|---|---|---|---|---|
| none | 4.1019 | 48 | 6 (12%) [6-25] | 2 (4%) [1-14] | 11 (23%) [13-37] | 29 (60%) [46-73] | 0.36 | 0.76 | 18 |
| polyramp | 4.1618 (+0.060) | 48 | 13 (27%) [17-41] | 2 (4%) [1-14] | 16 (33%) [22-47] | 17 (35%) [23-50] | 0.41 | 0.83 | 10 |

95% Wilson intervals; no boundary units. Classes from the labels alone: none 7 / 2 / 18 / 21, polyramp 15 / 2 / 20 / 11.

- **One main job: +15 points, 95% CI [−2, +30] (Newcombe), Fisher p = 0.12**: not a significant difference at n = 48.
  Unexplained falls 60% → 35% (−25 points [−42, −5], p = 0.02), mostly because fewer gated units fail the simulation.
- **Where the gain is.** By layer, one main job none / polyramp: L1 3 / 8, L3 3 / 2, L5 0 / 3. The gate's clean units
  are mostly single-token detectors of frequent format tokens: a newline ending a line (three units), the end of a
  paragraph (two), ' :' in arithmetic traces (two), arithmetic digits (two), '*', separators inside a Python call, a
  sentence-opening comma, ' our'. None's six are more often word classes: gerund nouns, a noun after a determiner,
  ' that', the first piece of a rare word, a newline ending a list item, 'c' as a variable.
- **Judge-free proxy** (proxy.json, 2000 windows, raw / random directions in the same halves): top-1 token share
  L1 / L3 / L5 none 0.27 / 0.21 / 0.18 (random 0.27 / 0.21 / 0.17), polyramp 0.47 / 0.28 / 0.18 (random 0.33 / 0.22 /
  0.17); effective tokens none 21 / 30 / 37, polyramp 5.6 / 16.5 / 29. On the audited units: top-1 share 0.28 vs 0.38,
  effective tokens (median) 18.7 vs 15.5. The proxy's gain is the same shape as the judged one: large at layer 1, gone
  by layer 5. (leakyramp, not judged: val 4.1979, proxy 0.39 / 0.24 / 0.19 vs random 0.35 / 0.21 / 0.17, half the
  coordinates zero.)
- **Against the bar.** The gate's best raw units reach 27% one main job, against 87% for TopK SAE features of next6's
  ungated codes (docs/recursive_generalization.md), and it costs 0.060 nats against the matched control (the go rule
  above allowed ~0.02). So the gate does not make the raw coordinates clearly readable, and what it buys is mostly
  token selectivity at the first layers, which a dictionary gives anyway.
- **Recommendation: drop the gate for the next pretraining** (keep `codegate=` in the trainer, off by default); the
  sparse dictionary stays the unit of interpretation. What would reopen it: a from-scratch arm whose loss gap is
  ≤ 0.02 nats with a one-main-job share clearly above none's (at 12% vs 27%, 80% power needs ~110 units per arm).

## A trit vocabulary table (embedding / tied head)

A trit E (32768 x 768, the tied input embedding and output head; int8 rows today) would cut the export by ~20 MB and
the decoder's weight reads by ~15-18 % per token. Post-hoc conversions of the current model
(runs/mix-d768-l12-v3-decay100m/step_268556; requantized to int8 rows; held-out loss on data/mix, unedited 2.8129;
`runs/tritE/`):

| E | data/mix | data/sft-mix |
|---|---:|---:|
| the model (int8 rows) | 2.8129 | 1.9794 |
| the same requantized (control of the swap) | 2.8132 | 1.9794 |
| float, rank 512 / 384 (SVD) | 3.192 / 3.492 | 2.391 / 2.725 |
| trit code rank 512 / 384, per-row scale, B refit | 7.041 / 7.548 | 6.645 / 7.396 |
| **full-rank trits** (E itself, per-row scale; threshold 0.7 / 0.5 / 0.3 of mean abs) | **3.314** / 3.407 / 3.618 | 2.479 / 2.556 / 2.752 |

- Post-hoc conversion is not usable as is; nobody proposed it (the small-scale trit tables were trained from
  scratch, latent-free, as BitNet-style results need quantization in the loop).
- The trained E uses its full rank: E's energy at rank 128 / 256 / 384 / 512 is 0.68 / 0.78 / 0.85 / 0.91 of D = 768,
  and a float rank-384 E alone costs +0.68. The rank bound is D, not the vocabulary: the byte-level proxy's rank-128
  trit code was full rank at D = 128 (docs/byte_level.md, PR #41). So a trit E should be full rank, not factored.
- Most of the factored codes' +4 nats is the rank: full-rank trits post hoc cost +0.50 (threshold 0.7). A short
  latent-free recovery fine-tune from the full-rank trits (the trit update with frac F = 5 on E, the rest of the
  model as is) is the cheap test; the expensive one is a trit E trained from scratch at d192 / d384 against the int8
  table.
- First probe of that recovery (the float twin edit/model.FloatHybrid in MLX, within ~0.004 nats of the integer
  model; only E's trits train, phase0/optim.LatentFree with acc_frac 5, tau 0.05, row scales frozen; batches of
  8 x 256 data/mix tokens; val on 48 windows; original E 2.795, ternarized 3.285): gamma 5e-4 reaches 3.15-3.18 in 50
  steps and holds through 300 (~27 % of the gap, ~500 of 25M trits flipped per step); gamma 1e-3 gets to 3.236 then
  drifts back to 3.39; 3e-3 and 1e-2 diverge (3.9, 5.8); training the row scales with Adam at lr 1e-3 alone makes it
  worse (3.50 with no trit moved). Next: per-row gradient normalization (a batch touches few rows, the per-tensor
  normalizer inflates them), 10-50M tokens with a decaying gamma, scales at a lr matched to their size, the rest of
  the model adapting too.
- 2000 steps (~4M tokens, gamma 5e-4 cosine to 0.1x, scales frozen; ~11-18 min on the GPU): next-token loss with
  the per-tensor normalizer 3.285 -> 3.042 (50 % of the gap, still falling); a per-row normalizer 3.215 (14 %: the
  updates get too small, almost no flips); **distillation** (KL to the original model's next-token distribution)
  3.020 (54 %; ahead of the plain loss by ~0.03 from step 1000 on; KL 0.37 -> 0.23). runs/tritE/ft_t_*.npy.
  Order for a real model: fine-tune first, ternarize E and distill it last, against the final model (E is
  fitted to the rest of the network).

### Recipe sweep on runs/vlm3-s2mix/step_13917 (phase0/trit_e_distill.py)

The model we will use. Float twin: original E 3.0803, ternarized (threshold 0.7, per-row LS scale) 3.6740 on the
48 val windows; exact integer held-out (data/mix / data/sft-mix): original **3.1048 / 1.8040**, ternarized post hoc
3.6978 / 2.2620. `uv run python -m phase0.trit_e_distill key=value ...` (logs runs/tritE/distill/<tag>.jsonl);
`python -m phase0.trit_e_ckpt SRC T.npy S.npy DST` writes the checkpoint (E = t << 8 int16, E.e = round(s 2^32)).
Every run: 1.02M tokens, gamma 5e-4 (cosine to 0.1x unless said), tau 0.05, F = 5, scales frozen, KL to the original
model; "frac" = share of the 0.594 gap recovered (float twin). Wall-clock times are under heavy contention (other
GPU / CPU jobs), 0.45-1.3 s per 8 x 256 step; compare tokens, not seconds.

| run | 128k | 256k | 512k | 768k | 1.02M tokens | flips/step at end |
|---|---:|---:|---:|---:|---:|---:|
| base (B 8 x 256, cosine) | 3.624 | 3.523 | 3.474 | 3.451 | 3.437 (40 %) | 51 |
| constant gamma 5e-4 | 3.771 | 3.584 | 3.502 | 3.553 | 3.471 (34 %) | 627 |
| B 32 x 256 (same gamma, 4x fewer steps) | 3.589 | 3.634 | 3.523 | 3.501 | 3.487 (32 %) | 42 |
| **layers 8-11 train too** (Adam lr 1e-5, float) | 3.517 | 3.485 | 3.409 | 3.377 | **3.366 (52 %)** | 46 |
| top-k teacher, k 64 + tail (pool of 4000 windows, 1M positions) | TOPK |

For reference, the 3000-step (6.1M token) frozen-rest run above: 3.340 (56 %); its checkpoint
runs/tritE/vlm-trit/step_13917 (trits / scales runs/tritE/best_vlm_t.npy / best_vlm_s.npy) measures **3.3516 / 2.0584**
exact integer (+0.247 / +0.254 over the int8 E; post hoc +0.593 / +0.458), i.e. 58 % of the exact gap on data/mix.

- The schedule is the main lever: a constant gamma keeps flipping ~600 trits per step and its val oscillates
  (3.50-3.55); the cosine decay converts the same flips into gains as the flip rate falls. The gain comes late,
  when gamma is low: noise-limited, not step-limited.
- Larger batches at the same gamma are worse per token (4x fewer steps, same per-step pressure); per step they
  are better (125 steps of B 32: 3.487 vs base 3.474 at 250 steps). Bigger batches need gamma scaled with them.
- The rest of the model adapting is worth more than everything else tried: training layers 8-11 (float Adam lr 1e-5,
  same KL to the frozen original model) reaches the 6M-token frozen result's level in 1M tokens (3.366 vs 3.437 at
  1M; it leads from the first eval). In the real fine-tune the trit E trains with the rest of the model, so the
  frozen-rest numbers are a pessimistic bound.
- A warm restart from saved trits with fresh accumulators costs (3.340 -> 3.36-3.37 over the first 200-400 steps):
  the accumulators hold the half-way pressure of ~25M trits. The script now saves them (int8 levels, <tag>_acc.npy,
  and the normalizer + step, <tag>_g2.npy) and `init=<prefix>` restores them; `init=... warm=-1` restarts without
  them, `warm=N` ramps gamma over N steps.

Recommended setting for the integer trainer's etrit option (the E trits trained in the next fine-tune, teacher =
the pre-fine-tune model, or the same model in KD mode):
- init: t = sign(E) where |E| > 0.7 mean|E| of the row, s = per-row least squares (t . E) / (t . t), frozen
  (training s with Adam at 1e-3 was harmful; a refit is untested here).
- trit update F = 5, tau 0.05, per-tensor g^2 normalizer, gamma 5e-4 peak with a cosine (or any) decay to 0.1x over
  the run; no constant tail at 5e-4. ~8 x 256 tokens per step; with B x T 4x larger, try gamma ~1e-3 (untested).
- loss: KL(teacher || student) on the next-token distributions (ahead of plain CE by ~0.03 at 4M tokens on the
  d768 base model); top-k teacher: see the table.
- train the rest of the model at the same time (it is the fine-tune); budget >= 1M tokens for E, more as gamma decays.
- continuing from a saved trit E: restore the accumulators with the trits (they are the trainer's E state anyway);
  without them, start at a low gamma (the decayed end value) rather than the peak.

## Grow as you learn (a curriculum with exact growth)

Train a very small model on one dataset to a good loss, grow it with `grow/` (exact: the grown model computes the
same function, docs/grow.md), then train the bigger model on the next dataset while keeping the first: repeat. The
idea combines curriculum learning with model growth; growing a trained model and continuing tends to reach a given
quality with less total compute than training the large model from scratch (Net2Net, bert2BERT, LiGO, the 2024
"stacking" results).

- Forgetting: training the grown model only on the next dataset pulls it away from the first (the forgetting seen in
  every fine-tune of the d768: chat SFT, VLM stage 2); keep ~20-30 % replay of the earlier data at every stage.
- Over-specialization: a tiny model trained to the last fraction of a nat on one narrow dataset can lose plasticity
  (features fit for A that the later stages have to unlearn); start with broad, simple data and stop at "good".
- The tokenizer is fixed for all stages: choose it for the final mix.
- Bounds: width <= 1024, layers <= 31, F <= 90 (docs/grow.md); a d192 -> d384 -> d768 path fits; repeated widening
  goes through the base width D0 (check that grow composes it).
- Test (small, a few GPU hours): d192 L4 on dataset A (TinyStories or Gutenberg) to a good loss -> grow to d384 L8 ->
  train on A + B with replay (B: Wikipedia / textbooks); against a d384 trained from scratch on the same total
  tokens and compute; measure loss on A and on B, total compute, modelbench. The compute half of this is now
  answered (below); the curriculum-and-replay half is not.

The schedule for the real run (a d192 L4 -> d384 L8 -> d768 L12 ladder, its cost model, and the gate experiment
that decides it): [growth_schedule.md](growth_schedule.md).

### Measured (2026-10-27): growth buys ~2x compute and no quality

A scaled-down version of the test above, on fineweb-edu V=19683 (2M-token validation), d32-d128, 18-70M tokens per
run. Every growth passed `grow --check` bit for bit. Three identical runs (d64 L4, 18M tokens) give the noise floor
the rest should be read against: **sd 0.0019**, spread 0.0045. Wall-clock repeats to 0.3 % within one session but
drifts ~10 % across sessions, so only compare wall times measured in the same chain.

| question | answer |
|---|---|
| does growing reach a given loss for less compute? | yes, **~2.0x** |
| does growing reach a better loss for the same tokens? | no: -0.017, +0.0095, -0.0032 (<= 5 sd, straddling zero) |
| `--opt keep` or `--opt reset`? | keep, by more as the model deepens (total 0.1590 against 0.1401 over four rungs) |

The saving is proportional to how much of training ran at the reduced size: a d32 L1 -> L16 ladder gave 2.25x, a
width-first d32 L1 -> d64 L4 path 2.14x, a d64 L1 -> d128 L4 path 2.00x, but a **single late rung (L4 -> L8) only
1.26x**. Quote the 2.00x: its arms and both from-scratch controls ran in one session, so their wall times are
comparable. It no longer rests on interpolation -- a from-scratch run given 478 s (46M tokens) is still 0.0036
behind what growth reached in 246.5 s.

**Aspect ratio dominated everything else measured, by 20-50x.** At equal body parameters d64 L4 beat d32 L16 by
0.188 (97 sd), and d128 L4 beat d64 L16 by 0.104 (53 sd), against a curriculum effect of ~0.01. Read this as a
penalty for deep-and-narrow rather than a case for width: at a fixed L2, d64 -> d128 was worth only +0.0163, and the
architecture effect halves per doubling. The bad shapes have aspect ratio D/L = 4; d768 L12 sits at 64, so this is
no warning about the planned model. What it does say about the growth path is **do not let depth run ahead of
width** -- the d192 -> d384 -> d768 plan above, which grows both, is the right shape.

`--ffn` is exact and works, but is not worth using for speed: F8 -> F16 at d64 L4 makes the pre-growth phase only
8 % cheaper, so there is nothing to save, and at 30M tokens grown (328 s, 5.3115) and from scratch (338 s, 5.3097)
are 0.9 sd apart. Its use is adding capacity to a finished checkpoint. One trap worth repeating for any axis: with
only a 6M-token decay after growing, F8 -> F16 recovered 26 % of the from-scratch gain and L4 -> L8 61 %, and the
ffn gap looked damning; it closed entirely once the grown model got a real 12M stable phase. New units start at
exactly zero output on every axis, so **judge a growth step only after a proper post-growth phase**, never off the
decay alone.

Operationally: set `wcap=268435456` for anything past ~50M tokens (a run died at 51.7M on the 2^29 guard, one row --
layer 1 QKV row 89 at 24x the median scale; `wcap=0` is the default and bit-identical when nothing clips). And with
sd 0.0019 at this scale, differences under ~0.01 are not worth chasing.

Caveats before carrying any of this to d768: these runs are at 10-100 tokens per parameter (badly undertrained,
which favours width), on V=19683 rather than 3^11, with a 2-9M-parameter body where the real model's embedding would
dominate. Full detail, and the MoE measurements below, in PR #158's docs/growth_experiments.md.

### Measured (2026-10-27): a grown layer stays nearly inert for a long time

`scripts/research/actpred.py` asks how predictable the residual stream is from itself -- the question behind
EAGLE-style feature prediction and early-exit layer skipping. For skipping the answer is flatly no: the delta a
block adds is exactly zero for 0.00-0.01 % of values and **0.000 % of rows**, so no block is ever exactly
skippable, and bit-exact prediction of the int8 views downstream actually reads (`hq`, the codes `c8`) reaches
~2.5 % of values against the ~1.5 % that are zero anyway. An unconstrained float64 least squares map -- an upper
bound on any cheap int8 predictor -- explains R^2 0.21-0.61 of a block's delta and 0.52 of the next position's
state. Same conclusion `ffn_sparsity.py` reached from the code side, now for the stream.

The useful result was a by-product. 1 - R^2 of the identity is the share of the outgoing state a layer actually
creates, which measures how far a grown layer has travelled from the exact zero it starts at:

| d64 L8, 16384 held-out tokens | new layers | layers already there | ratio |
|---|---|---|---|
| never grown (1,3,5,7 as a null split) | 19.4 % | 15.6 % | 0.8x |
| grown L4 -> L8, a 6M-token decay only | 4.5 % | 34.3 % | **7.6x** |
| grown L4 -> L8, then a 12M stable phase | 8.7 % | 18.9 % | **2.2x** |

A freshly grown layer is close to a no-op and the original layers take up its slack; 12M tokens is not enough to
equalise them. That is a plausible mechanism for the result above -- growth reaches a given loss in half the
compute but **no better loss for the same tokens**, because much of what it adds is not yet doing anything. It is
also a cheap training-free diagnostic: measure contribution after a growth step instead of guessing the
post-growth budget, and read a ratio near 1 as the new layers having arrived. Whether an auxiliary target for the
new layers shortens that is untested, and is the one form of activation prediction here that looks worth trying.

Re-run on **`base-v3` (d768 L12 V32768)**, 12288 held-out tokens tokenized with the checkpoint's own BPE, so the
small-scale conclusions above are not the only evidence. The negative result holds at real scale: **0.000 % of rows
have a zero delta** in any of the 12 layers, so nothing is exactly skippable, and bit-exact prediction of the int8
views reaches ~4 % of values against the ~2 % already zero. The linear fit there is if anything understated (12288
tokens is just under the 20 x D a 768-wide fit wants, and the ridge absorbs the rest), which only strengthens a
negative. The EAGLE direction gives R^2 0.50-0.55 at every layer, against 0.52 at d64-d128 -- strikingly stable.

Two things the d768 run settled:

- **The contribution metric transfers across a 12x change in width.** A never-grown d768 L12 is U-shaped and spans
  9-31 % (31.1 % at layer 1, a minimum of 8.7 % at layer 9, back to 26.7 % at layer 11) -- nearly the shape the
  never-grown d64 L8 gave (28.7 % -> 13.5 % -> 18.1 %). So a freshly grown layer's 4.5 % sits *below the natural
  floor* rather than inside the normal spread, and the 7.6x / 2.2x ratios are not an artifact of toy models.
- **It reproduces a known defect.** 21.3 % of layer 0's `hq` values are exactly 0 against ~1.3 % in every other
  layer, which is what the model card's "layer 0's input gain decayed to 0.02 under weight decay" does to a
  quantized norm. Independent corroboration that the measurement sees real structure. The separate >100 %
  contribution at layer 0 is generic rather than pathological: its cube grows the stream ~80x (median |x| 934 ->
  74640), so the identity explains none of the outgoing variance.

### Measured (2026-10-27): the inertness is repairable, for free, and repairing it buys nothing

The obvious follow-up: force the grown layers to be used. `lr_layers=KEY:F` (already in the trainer, kept in
RUN/lr_mult.txt, bit-identical at 1) can aim a multiplier at one tensor, and inspecting the checkpoints says which
tensor. At growth the master is exactly 0 while the row scale is inherited, so the rule halves the scale repeatedly
and the layer ends up capped at a small output magnitude: after a 6M decay the cube's scale is **0.43** of the
established layers', the attention output's 0.52. The cube is the laggard, so that is where to aim.

| arm (d64 L8, grown L4 -> L8 interleaved) | val(2M) | vs base | `C` scale new/old | contribution ratio |
|---|---|---|---|---|
| 6M decay only, no boost | 5.4296 | -- | 0.43 | 7.6x |
| ... cube x4 during the decay | 5.4469 | +9 sd | 0.96 | 3.9x |
| ... every tensor x4 during the decay | 5.4640 | +18 sd | 0.87 | 5.5x |
| ... cube x16 during the decay | 5.4813 | +27 sd | 1.98 | 1.6x |
| 12M stable + 6M decay, no boost | 5.345738 | -- | 0.84 | 2.3x |
| **... cube x2 through the stable phase** | **5.346172** | **+0.2 sd** | **1.00** | **1.9x** |
| ... cube x4 through the stable phase | 5.349707 | +2.1 sd | 1.36 | 1.5x |
| ... cube x4, stable and decay | 5.360713 | +7.9 sd | 1.36 | 1.6x |

Read against sd 0.0019. Timing and dose are most of the damage: a x4 during the decay costs 9 sd, the same x4
through a stable phase 2.1 sd, and **a x2 through a stable phase lands the scale at exactly 1.00 -- the collapse
fully repaired -- for 0.2 sd, which is nothing**. No arm clipped; `wcap` was armed at 2^28 and never fired.

So the collapse is real, it is repairable with an existing flag at no cost, and **quality does not move**. Note that
the x2 arm brings the *scale* to 1.00 but the contribution only to 1.9x: giving a layer back its dynamic range does
not give it anything useful to put there. The constraint was real and it was not binding. Inertness is a correlate
of growth's missing quality, not its cause; only tokens fix it (time alone takes the scale 0.43 -> 0.84).

Two side results. The post-growth warmup is **not** the culprit: `warmup_tokens=0` against 1000000 differs by
0.33 sd (5.345738 against 5.346372). And the inertness is not an artifact of a small FFN: the cube is `D x F^2`, so
at d64 F8 it is 19 % of a layer while at d768 F80 it is 66 %. Repeating the whole protocol at **d64 F40** (cube
~72 % of the layer, next6's regime) gives contribution 4.1 % against 29.4 % = **7.2x** and a cube scale of **0.47**,
against 7.6x and 0.43 at F8. It transfers.

### Measured (2026-10-27): an earlier layer's work stays legible at the top of the stack

The precondition for a model that can talk about its own activations without being shown them. Reporting on a
*later* layer would cost at least as much as running it, and on the *same* layer is self-reference, so the only
feasible version is reporting on what the model has already done -- which needs the earlier layer's work to still
be present further up the stream. `scripts/research/selfknow.py` recovers layer L's FFN codes (the unit a
transcoder reads) from the residual stream entering layer M > L with a ridge probe, fit on half the tokens and
scored on the other half. No training of the model.

On `base-v3` (d768 L12, 24576 tokens), layer 0's codes read off the **final** stream twelve layers later:
**R^2 0.720**, and **54.5 %** of its top-8 units out of 160 recovered, against 12.3 % for naming the same
eight every token and 6.4 % for the shuffled control. Over every (L, M) pair the decay flattens rather than
vanishing -- mean R^2 0.931 / 0.850 / 0.789 / 0.747 / 0.717 / 0.692 at gaps 1 / 3 / 5 / 7 / 9 / 11. The stream
dilutes earlier layers' work; it does not erase it. Decay is also *slower* at d768 than at d128 (0.819 against
0.608 at gap 4), so depth does not sink this.

Two controls carry the result, and the first changes how a small-model run reads. "Always name the same features"
is a strong baseline when there are few units: at d128, F=8 means top-8 of 16, nearly half, so an 89 % overlap is
only +35 pp over static. At d768, F=80 means top-8 of 160 and the same measurement is **+62 pp**. Small-F models
understate this effect for a structural reason, so do not tune on them. The shuffled control (layer M's state
against a different token's codes) sits at chance, 6-9 %, with R^2 strongly negative, so the probe has learned
token-specific structure rather than marginal statistics.

**Which basis, though.** PR #162's audit of `runs/next6` finds the raw code coordinates are *not* a privileged
basis: on a judge-free proxy they are exactly as token-selective as random directions in the same code half (0.20 /
0.16 / 0.15 against 0.20 / 0.17 / 0.14 at layers 2 / 6 / 10), and under blind simulation they score 10 % one-job and
65 % unexplained. That is visible in the arithmetic too -- `codes()` divides by the L-infinity max but `ac` carries
the reciprocal, so what reaches the cube is the L2-normalised projection, and `(Ru) x (Sv) = (R x S)(u x v)` is
absorbed by `C`: rotating the code basis and compensating in `W_xy` and `C` leaves the function identical, up to int8
rounding. So **R^2 above is basis-independent and stands** (an orthogonal map preserves SSE and SST alike, and a
linear probe can realise any rotation), but **top-k identity is basis-dependent**: it measures recovery of a
particular coordinate pattern, not of "which features fired". For a report vocabulary use the units that same audit
found clean -- TopK SAE features on the codes (87 % one job) or attention heads (40 % one job, 20 % related) -- not
raw coordinates.

**Which units, measured three ways (2026-10-27).** `selfknow.py` probes three targets from the same stream and they
disagree in a way that decides the vocabulary. Read off the *final* stream of `base-v3` (gap 12), against a "name the
same units every token" baseline:

| target | R^2 gap 1 | R^2 gap 12 | margin gap 1 | margin gap 12 |
|---|---|---|---|---|
| FFN codes (top-8 of 160) | 0.931 | 0.720 | +62.4 pp | **+42.2 pp** |
| raw attention output (top-8 of 768) | 0.533 | 0.377 | +32.1 pp | +11.1 pp |
| head activity (top-2 of 8) | 0.544 | 0.351 | +23.5 pp | **+5.0 pp** |

The codes are well retained but are not a privileged basis (PR #162). The heads *are* privileged and are the cleanest
native units that audit found, but they are not retained: at the top of the model, naming the two most active heads of
eight beats naming the same two every token by **5 points**; at gap 1 it is 23.5. A report generated at the output can
describe recent layers' heads, not early ones.

So sparse-dictionary features on the codes are the only candidate with both properties -- 87 % one job in PR #162, and
they inherit the codes' retention, being a function of the codes which are a function of the stream. Heads looked like
the cheaper option, needing no dictionary; this says they are the wrong one.

The asymmetry is structural: `c8[L]` is computed *from* `x[L]` and the residual connection keeps `x` alive, so
recovering the codes is close to recovering the stream and recomputing them, while the attention output is an
*injection* that must be un-mixed and survive later layers. The codes' retention is therefore structural rather than
impressive.

A small-model warning, the third this session: at d128 (H=4) the head target looked unrecoverable at R^2 0.02-0.16.
That was degeneracy, not a result -- one head dominated 94 % of tokens so the activity barely varied. H, like F, has
to be realistic before a proportion measured on a toy means anything.

What this does and does not establish: the information a self-report would need is present where the report would
be generated, and a linear read suffices, which is a lower bound on what the model itself could do. It is not the
same as the model being able to *say* it. That needs a report head, and then a causal check -- edit the activation
with the fact-editing machinery and see whether the report moves; if it does not, the head is confabulating, which
is the default failure of anything trained to describe itself. The probe is also thin (12288 fit tokens for a
768-wide fit, ridge-absorbed), so these scores are conservative.

## The tokenizer: a 3^11-token BPE, a trit E and a factored output head

The current tokenizer (data/mix/tokenizer.json: byte-level BPE, 32768 tokens, ByteLevel pre-splitting only) merges
digits arbitrarily ("936" -> "9" "36"); the chain-of-thought errors of the postv4 run were mostly in reading digits out
of such chunks. Open models checked 2026-10-20 (their tokenizer.json): DeepSeek-V4-Flash byte-level BPE 128000 (+1283
special, vocab_size 129280, untied), numbers split in groups of <= 3 digits (`\p{N}{1,3}`), CJK runs split first;
Qwen3 151643, single digits; SmolLM2-135M 49152, single digits (`individual_digits`); reported: Llama 4 ~200k,
GLM-4 ~150k, Gemma 2/3 256k (SentencePiece, single digits).

Plan (the user's choice): a byte-level BPE of exactly 3^11 = 177147 tokens (ids = 11 trits), DeepSeek-style
pre-splitting (digit groups or single digits; CJK; punctuation / whitespace runs), trained on the final mix
(English, es/fr/de/pt/it, Python, tern, math), our special tokens kept (chat, think, image, mask).
- Growth leaves the vocabulary alone (grow/ widens E with zero columns), so the tokenizer is fixed once and the model
  starts small (~d384) and grows when it saturates (above: grow as you learn).
- The embedding dominates a small model: 177k x 384 = 68M parameters vs ~20M in the layers; keep it cheap with a trit
  E (~1.6 bits / value: ~14 MB at d384) and a factored output head (below) instead of a flat 177k-way softmax.
- Rare tokens are under-trained: initialize a token's row from its pieces (the mean of its sub-token / byte
  embeddings), and place related tokens under shared tree branches (clustering / co-training: the trit-tree study
  found byte order no better than arbitrary).

### What was built (2026-10-20): data/next/tokenizer.json, data/next-small, data/next/groups.npy

`phase0/next_vocab.py` (stages text, sample, train, build, report) and `phase0/next_groups.py` (text, acts, cluster);
the trainer and the encoder are tern (`examples/train_tokenizer.tern`, `examples/tokenize.tern` on
`tern/std/bpe.tern`), extended for this: a split pre-tokenizer, vocabularies up to 2^18, uint32 token files, a nested
start (docs/web_data.md "The 3^11 tokenizer").

- **The tokenizer** (`data/next/tokenizer.json`): byte-level BPE, exactly 3^11 = 177147 ids (0..177146), an HF
  `tokenizers` file (tern's encoder = HF's, token for token: `tests/test_bpe_split.py`). Pre-tokenizer: DeepSeek-V3's
  sequence with single digits: `\p{N}` (each digit its own piece), `[一-龥぀-ゟ゠-ヿ]+` (CJK runs), then
  `[ASCII punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) |
  \s+`, then ByteLevel without its regex. Special tokens: data/mix's at the same ids (`<|endoftext|>` 0, chat 1-4,
  think 5-6, `<|reserved_0|>` 7 = the image placeholder, `<|reserved_1|>` 8 = the diffusion mask), with id 9 renamed
  `<|back|>` (the backspace token below); 10-16 stay reserved.
- **Single digits, not groups of <= 3**: a number's digits are then always the same ten tokens, whatever the number's
  length and position, which is what the postv4 chain-of-thought errors (reading digits out of arbitrary chunks) call
  for; `\p{N}{1,3}` groups from the left of the run, so "1234" is "123" "4" while "234" is one token, and the same
  digit's place value is spread over 1110 tokens (Qwen, SmolLM2, Gemma, Llama 1-2 also split single digits). The cost,
  measured with a `split3` tokenizer trained the same way: math text takes ~7 % more tokens, Python ~3 %, prose 1-2 %.
  `--pre split3` builds that variant.
- **Nested on the 32k** (docs "Nested vocabularies"): ids 0..32767 are data/mix/tokenizer.json's tokens, and its
  32495 merges are the first merges, unchanged (the trainer's `init=`: training continues from the words as the 32k
  encodes them); 144379 new tokens follow. Feasible because outside numbers the split pieces are GPT-2's (letters
  with an optional leading space, punctuation runs with an optional space); what the split makes unreachable are the
  old tokens holding a digit next to anything (929 tokens: " 1987", "14", " 3", ...). Of the old ids, 1127 never occur
  in the 80M tokens of data/next-small. Nesting costs nothing measurable: against a 3^11 tokenizer trained from
  scratch on the same sample, held-out bytes per token differ by <= 0.04 % (English, Python, math), 0.2 % (German).
- **Training text**: a 1.65 GB balanced sample (MB): FineWeb-Edu 300, Python 210, FineMath 180, Cosmopedia 120,
  Wikipedia 120, Gutenberg 90, TinyStories 30, chat 90 (data/mix/text), Wikipedia es / fr / de / pt / it 45 each
  (pile-v5's shards), Europarl 45 (the non-English side of the 5 pairs), pile-v5's sources 150 (data/raw-pile/cache
  decoded: reasoning, chat, dictionaries, translations, ...), the repository's tern 4; the chat template's tokens as
  newlines. 3.59M distinct words; 28 s on 6 workers, 6.3 GB peak (the 32k took 5 s on 295 MB).
- **Bytes per token** on each source's held-out text (higher is better; tokens per byte is the inverse):

  | source | 3^11 | 32k (data/mix) | change |
  |---|---:|---:|---:|
  | FineWeb-Edu | 4.82 | 4.52 | +6.6 % |
  | Python | 3.75 | 3.31 | +13.4 % |
  | FineMath | 3.53 | 3.51 | +0.3 % |
  | Cosmopedia | 5.57 | 5.06 | +10.0 % |
  | Wikipedia (en) | 4.76 | 4.41 | +7.9 % |
  | Gutenberg | 4.27 | 3.83 | +11.5 % |
  | TinyStories | 4.20 | 4.05 | +3.6 % |
  | chat | 4.90 | 4.59 | +6.9 % |
  | Wikipedia es / fr / de / pt / it | 4.22 / 4.08 / 4.11 / 4.28 / 4.26 | 2.90 / 2.60 / 2.67 / 2.85 / 2.78 | +46-57 % |
  | Europarl (5 languages) | 5.24 | 2.89 | +81 % |
  | pile-v5's sources | 4.26 | 4.00 | +6.5 % |
  | tern (held-out files) | 2.94 | 2.70 | +8.8 % |

  Math gains nothing: the larger vocabulary's gain is spent on single digits.
- **Numbers**: "In 1987, 3.14159 of 1,234,567 apples cost $12.50" is `In` ` ` `1` `9` `8` `7` `,` ` ` `3` `.` `1` `4`
  `1` `5` `9` ` of` ` ` `1` `,` `2` `3` `4` ... ` $` `1` `2` `.` `5` `0` (the 32k: ` 1987`, ` 3` `.` `14` `159`, ` 1`
  `,` `234` `,` `5` `67`, ` $` `12` `.` `50`). The space before a number is its own token. The only tokens holding a
  digit are single characters (the ten digits and other `\p{N}`: superscripts, fractions, Arabic-Indic digits, ...)
  and the 929 unreachable old ones.
- **Vocabulary use** (counts in data/next-small/train.bin, 80M tokens): seen at least 1 / 10 / 50 / 100 / 1000 times:
  98.2 / 90.0 / 43.0 / 25.6 / 3.9 % of the 177147 ids (unseen: 1127 old ids, 1981 new). A pretraining run of a few
  billion tokens sees ~50x these counts.
- **The test data** (`data/next-small`): 80.2M train tokens, 2.05M valid (+ valid_<source>.bin for the 16 sources),
  uint32 ids, `"dtype": "uint32"` in meta.json (a build since trit11, docs/web_data.md: trit11, 2.2 bytes per token),
  the layout of data/mix (documents ending with 0, stratified-shuffled).
  Shares: FineWeb-Edu 22 %, Python 14, FineMath 13, pile-v5's sources 12.8, Cosmopedia 8, Wikipedia 6, chat 6,
  Gutenberg 5, Wikipedia es / fr / de / pt / it 1.6 each, Europarl 2, TinyStories 2, tern 1.2; taken after the
  tokenizer's sample where the source has enough text (all but tern). `hybrid_int_train train RUN data=data/next-small
  vocab=177147 head=two groups=data/next/groups.npy ...` trains on it.
- **The groups** (`data/next/groups.npy`, 243 x 729, option 1 of "Getting the groups" below; `data/next/groups.json`
  says which version it is): the current model (runs/pile5/step_14783, the 32k tokenizer) over 4.46M positions of
  data/next-small's text (its first 12M new tokens, tokenized again with the 32k; `hybrid_int_train acts`, the GPU
  forward, layer 11 = the residual stream the final norm reads, times the norm's gain, normalized per row). A row is
  the context of the new token starting where its old token ends: 94 % of the new tokens start at an old boundary
  (the others, mostly digits after the first, are left out: the old model never saw that boundary). Per token the
  mean context direction; 121k tokens have at least one context, 7233 at least 50. Tokens with n < 50 contexts mix in
  (weight 1 - n / 50) the direction predicted from their old-tokenizer pieces: the mean of the old E rows of the 32k
  BPE of the token's bytes, mapped into context space by a ridge regression fitted on the frequent tokens (held-out
  cosine 0.81, against 0.20 for the raw piece mean). Then balanced spherical k-means (each round every token proposes
  to its best group with room, a group keeps its best proposers), 10 rounds (mean cosine to the centre 0.946); the 17
  special tokens fixed in group 0. Groups look like contexts: Python attributes (`.values` `.count` `.update` ...),
  German nouns, capitalized sentence starts, Spanish / Italian word pieces, frequent English nouns. The largest
  group holds 17.5 % of the token mass (the most frequent words), the median 0.06 %. Because the GPU was shared
  (~1.3k rows/s instead of ~2.7k alone), the forward used 4.46M of the 13.5M prepared positions, so 96 % of the
  tokens lean mostly on their pieces: `phase0/next_groups.py acts --rows N` continues it (ctx.npz resumes), then
  `cluster` rewrites the map (and groups.json). Memory: the trainer's `acts` holds its whole chunk (~8 GB for 2M
  positions at d768), hence chunks of 262144.

### The output head for 3^11 tokens

A flat head over 177147 tokens at d768 is 136M multiply-adds per token, more than the rest of the d768 model
(~85M), and in training its logits would be ~2.9 GB of int32 per 4096-token sequence if stored (streaming avoids that, below). Factored heads (the token id's
trits name a path; p(token) = the product of the choices on it), per token at d768:

| head | rows scored | multiply-adds | vs the rest |
|---|---:|---:|---:|
| flat, 32768 (today) | 32768 | 25M | ~30 % |
| flat, 177147 | 177147 | 136M | ~160 % |
| 11-level ternary tree, greedy / beam 9 | 33 / ~300 | 25k / 230k | 0.03 / 0.3 % |
| **two-level, 3^5 groups x 3^6 tokens** | 243 + 729 = 972 | 750k | **~1 %** |

- **Two-level** (class-based softmax: Goodman 2001, Mikolov et al. 2011): a 243-way softmax over groups, then a
  729-way softmax over the chosen group's tokens; id = 5 group trits + 6 in-group trits (243 x 729 = 3^11; the most
  balanced split, ~421 x 421, would not be whole trits). The favourite: two rich softmaxes instead of eleven linear
  3-way decisions (the likely source of the tree's ~0.1 bits / byte on bytes, docs/trit_tree.md), and two sequential
  steps for the dispatch-bound decoder instead of eleven. Token rows tied to E; the group rows add ~190k parameters.
  Training touches the 243 group rows and the target group's 729 per position. It depends on the grouping: groups of
  tokens interchangeable in context (clustering a flat model's output rows), not arbitrary ones.
- **Picking the most likely token is not greedy per level**: p is a product, so the best group need not hold the best
  token (a group of 0.40 spread over many mediocre tokens loses to one of 0.35 with one token at 0.9). Sampling level
  by level is exact (it draws from the same distribution as a flat softmax); for argmax score the top few groups
  (top 3: ~2400 rows, ~2 %) or the tree with a beam; exact search prunes on the running product (it only shrinks).
  The two-level search can be certified: p(token) <= p(group), so once the best token found beats the next unscored
  group's probability it is the true argmax (else score that group and check again); the same bound gives exact
  top-k. Rare tokens are not at risk here: one is the argmax only when its context makes it likely, and then its
  group ranks high too.
- **Rare tokens and the grouping**: a token's probability is capped by its group's, so a rare token in a group that
  does not fit its contexts stays underpredicted however well the in-group softmax learns, and clustering on output
  rows is least reliable for exactly those tokens (their rows are poorly trained). Mitigations: group rare tokens by
  their pieces (shared sub-tokens, or their sub-piece embeddings), re-cluster once the rows settle (ids remap),
  mix frequent and rare tokens in each group. The test's frequency buckets show whether the cost is there.
- **Getting the groups** (they are needed before training, and the best ones come from a trained model):
  1. Borrow from the current model (the favourite): run it over the corpus, locate the new tokenizer's tokens, and
     average per token the hidden state just before it ("the contexts that predict it", the same h the linear group
     decision reads); for rare tokens add the token's text through the old embeddings (the mean of its old-tokenizer
     pieces). One forward pass over some tens of millions of tokens plus clustering.
  2. Brown clustering (Brown et al. 1992, made for class-based LMs): classes from bigram co-occurrence counts, no
     model, CPU; the fallback and a baseline.
  3. Refine during training: re-cluster on the model's own rows at checkpoints (each grow stage). The groups are a
     permutation table (token -> group, slot), not the tokenizer's ids, so a regroup permutes E's and the head's rows
     with no re-tokenizing; not function-preserving (the head's structure changes): expect a small bump that recovers.
  Constraints: exactly 729 tokens per group (size-constrained k-means, or recursive 3-way splits as in
  docs/trit_tree.md: 243 = 3^5), frequent and rare tokens mixed, special tokens (chat, think, image, mask) in a
  fixed group.
- **A shared group part in E** (optional): E[t] = R[t] + G[group(t)], R the trit rows, G one int8 row per group (243
  x D, ~190k parameters at d768), shared with the head's group rows. G is trained by every member, so a rare token
  starts from its group's meaning and R learns only the difference; G = 0 at the start leaves the model unchanged.
  Only useful with meaningful groups. Related: subword-sum / hashed / cluster-shared embeddings for rare words.
- **Speed is in the kernel**: the decoder is dispatch-bound (the trit E gained 2.4 %), so a head of 11 (or 2)
  sequential decisions must run as one fused kernel, not one dispatch per level.
- **What it costs elsewhere**: anything needing the full distribution (distillation's KL to a teacher, evaluations
  ranking all tokens) has to work on the top groups / top-k or search the tree.
- **Is a factored head a step backwards?** Large models went flat because factored heads lose some quality, one
  big matmul suits GPUs, and their head is a small share of the work (DeepSeek-V4-Flash: 129k x 7168 = 0.9B
  multiply-adds vs ~13B active, ~7 %). At 114M with 177k tokens the flat head would be ~160 % of the model, which is
  why small models use small vocabularies (SmolLM2: 49k). The factored head is only needed for 3^11 on a small
  model; the alternatives are (A) a ~48k flat vocabulary (the safe default) and (C) a large input vocabulary with a
  small output one (reported to help small models: "Over-Tokenized Transformers", 2025; to verify). Decide by the
  test: two-level at <= ~0.03 bits / byte over flat, or fall back to A / C.
- **Both at once**: a flat head is exactly a two-level head with p(token | group) = the flat softmax restricted to the
  group (the same tied rows) and p(group) = the sum of its tokens' flat probabilities (group score log-sum-exp of
  theirs). So the in-group part is the flat head itself, and only a group scorer (243 rows, w_g . h) is new: trained
  to match the flat group probabilities, it gives one model with an exact mode (all 177k scores) and a fast mode
  (scored groups only; in-group probabilities exact), switchable at any time; adding it to a flat model leaves the
  exact mode unchanged.
- **Training both ways**: the two-level loss at every position (~1k rows), the flat loss plus the group scorer's
  distillation on a sample of positions. The flat sample is required: the in-group softmax is unchanged by adding a
  constant to a group's scores, so two-level training alone lets the groups' offsets drift and miscalibrates the
  exact mode. Head cost per position at d768: flat everywhere 136M multiply-adds (~160 % of the rest), flat on 1 in
  16 ~9.3M (~11 %), 1 in 64 ~2.9M (~3.5 %). Possibly more flat positions in the decay. The mixed scheme saves
  compute, not memory: the flat loss never needs its logits stored. It streams over chunks of E (Cut Cross-Entropy,
  Wijmans et al. 2024): the forward keeps per position only the target's score and the log-sum-exp, the backward
  recomputes p_t chunk by chunk (dh = sum p_t e_t - e_target, dE_t = p_t h), and skipping negligible p_t saves part
  of the backward. In integers the one-pass rescaled sum is not exact (as for attention above), so three exact
  passes (max, sum, gradients) as `attn=recompute` does; memory is then one chunk, plus E and its optimizer state. Integer detail: the softmax sum over 177k exponentials can
  overflow int32 (64-bit accumulator; check the kernel).
- **The full distribution streams exactly**: with two-level training only, all 177k probabilities (for distillation or
  ranking every token) come from one 243-way softmax over the groups and 243 independent 729-way softmaxes, multiplied
  in Q30 (p(group) x p(token | group): 64-bit or Q30 arithmetic, so rare tokens near 1e-6 do not round to 0). No softmax
  spans the vocabulary, so each is exact in one block (max, then sum) with none of the order-dependent rescaling of a
  single-pass flat softmax; groups are independent (one threadgroup each on the GPU, the same integers in any order),
  and each group's scores can be dropped once its softmax is done. A separate streaming flat loss is not needed.
- **What exists** (docs/integer_hybrid.md "Two-level head"): the two-level head with two-level training, in the
  spec (`tern/intref_head2.py`), the trainer (`head=two groups=FILE`: the scorer `grp`, cfg's NG, the map in every
  checkpoint; CPU and GPU bit for bit the spec) and the decoder (sampling group then token, the certified greedy
  search, the full distribution in Q30; on the GPU one fused dispatch, `dn_head2`, also on a trit E). Training
  computes only the target groups' logits (the gathered head: the head's products N S D instead of N V D, the same
  integers; at d64 / N 2048 a step is 5.0 ms at V = 32768 vs the flat head's 23.5, 12.6 ms at 3^11, where the flat
  head is outside its bound). Vocabularies up to 2^20 (3^11 tested: the trainer bit for bit the spec, uint32 token
  files through data, training, eval, the decoder and modelbench), block diffusion (`mixed=`: the two-level loss on
  the masked positions; the `diffusion=1` sampler draws group then token), grow/ (the scorer widens as E),
  `teacher=` distillation into a two-level student (KL over every token through its two-level product, from a flat
  or a two-level teacher; the dense head). Still to do: the flat sample + group-scorer distillation of "Training both
  ways" and the per-step O(V D) work (the rule over all of E, its copies). The 3^11 BPE and context-vector groups
  exist now ("What was built" above: data/next/tokenizer.json, data/next/groups.npy).
- **Nested vocabularies**: building the 3^11 BPE so that its first ~48k merges are a 48k BPE's makes the small
  vocabulary a prefix of the large one (shared ids), which eases moving between the two.
- **Evidence so far** (docs/byte_level.md, "Factored output heads at large vocabularies": the bytelevel/ token
  proxy, D = 128, 20 M bytes per run, V = 3^6, 3^8, 3^9, a Gutenberg book corpus since FineWeb was not reachable
  from the cloud job, 2 seeds for the main runs, seed spread <= 0.006): the two-level head with context-vector
  groups is +0.01 / -0.03 / -0.035 bits per byte against the tied flat softmax, and with an untied G -0.012 /
  -0.043 / -0.058 (level with a flat head that has its own output table, for 20k parameters instead of 2.5M).
  **The cost shrinks with depth** (every factored head gains 0.01-0.03 per trit level), so at 3^11 the two-level
  head should sit at or below flat, inside the <= 0.03 bar: no need for the 48k fallback, at this scale.
  Groupings: context vectors best at every V (0.02-0.05 ahead of id order); Brown and frequency-balanced
  groups land on either side of id order depending on V; a
  mid-training regroup as tried (balanced k-means on the token rows) moved 54-80% of the tokens and ended
  0.04-0.06 worse; G tied to the group scorer's rows hurts (+0.02-0.03), untied helps (~-0.02). **"Both at once"
  does not hold up**: mixed training keeps the fast (two-level) mode as good as two-level training but the exact
  (flat) mode drifts, +0.04-0.14 (flat on 1/4 of positions) to +0.29-0.69 (1/64), worse at larger V; a scorer trained on a
  flat model loses 0.02-0.09 in fast mode. So train two-level only and use the two-level product, an exact
  distribution over all tokens, wherever a full distribution is needed. Decoding: sampling is exact level by
  level; the certified two-level argmax needs 2.0-2.6 groups on average (exact top-10: 7-13). Trees with
  context-vector groups are better still (-0.11 at 3^9) but carry ~1.5 V x D node rows (~200M parameters at 3^11
  x d768); a tree with leaf rows tied to E is the untested variant worth a look. The streaming flat loss (one-pass
  and the integer trainer's three exact passes) is implemented and checked: 12 MB instead of 1.45 GB per 1024
  positions at 177k. Caveat: small models and short training; the 3^10 vs 3^11 run below is the real test.

- **The map: the current one vs one from next6's E rows (2026-10-22; no training of the model).** The question was
  whether next6 would do better with a map built from its own trained E rows than with data/next/groups.npy (balanced
  spherical k-means of pile5's context vectors, before training). An earlier measurement (overmann/group_maps.py on
  branch overmann-experiments) found the E-based map's groups much easier to pick with an untrained scorer: the dense
  pick in the top group 71.5 % of the time vs 23.6 %. That counted only the group term. The loss is
  -log p(g(y) | h) - log p(y | g(y), h), and grouping tokens with similar E rows also makes the choice inside the
  group harder. `scripts/research/groupmap.py` measures both terms on the targets, under the same scorer training for
  every map. Everything except the group scorer is frozen, so one dump of the features serves every map. The dump is
  runs/next6/step_47616's exact integer forward (localwindow.py's lean forward, checked against Trainer.forward), on
  230 non-overlapping 1024-token windows of the mixed next-pile valid.bin with its loss mask: 200 windows train the
  scorers (167k positions train, 30k validate) and 30 windows (30,248 positions) evaluate. The within-group term is
  exact: the model's integer token scores (E's trit rows · the quantized h, with the scales), restricted to each
  map's group of the target. The current map's trained-grp group term plus its within-group term equals the model's
  own two-level loss, integer for integer, at all 30,248 eval positions. The group term is a float proxy for the
  trainer's integer update of grp: softmax regression on the real h, initialised from the members' mean real E rows
  (init_grp's init), full-batch Adam lr 1e-4, L2 0.01, 1200 steps, the best validation step. The lr and L2 were picked
  on the current map's validation positions. On the current map the proxy lands 0.082 ± 0.003 nats above the real
  trained grp, in the group term. The maps: "emap" is next_groups.balanced_kmeans on next6's unit E rows, with the 17
  special tokens in group 0, as overmann/group_maps.py did. "ctx" is next_groups.py's procedure on next6's own states
  of the training windows. Only 354 tokens have ≥ 50 contexts there (54 % of positions), so the other tokens take
  their E row and ctx is mostly emap (68 % of token pairs grouped together in one are together in the other; current
  vs either: 7.5 %, chance 0.4 %). Held out, in nats, ± the standard error paired over positions:

  | map | group scorer | total | group | within | target group top 1 / 2 / 4 / 8 |
  |---|---|---:|---:|---:|---|
  | none: flat softmax over all 177,147 | — | 4.047 ± 0.021 | — | — | (token top 1: 38.2 %) |
  | current | **trained grp (real, 47.6k steps)** | **3.377 ± 0.020** | 1.473 | 1.904 | 63.5 / 75.4 / 83.7 / 89.3 % |
  | current | proxy-trained | 3.459 ± 0.020 | 1.555 | 1.904 | 62.4 / 74.4 / 83.1 / 88.5 % |
  | emap | proxy-trained | 4.117 ± 0.020 | 1.718 | 2.399 | 60.8 / 72.2 / 80.9 / 86.1 % |
  | ctx | proxy-trained | 4.078 ± 0.020 | 1.602 | 2.475 | 62.7 / 75.9 / 83.1 / 87.8 % |
  | current | untrained (mean E rows) | 6.465 | 4.561 | 1.904 | 24.8 / 32.3 / 41.4 / 49.4 % |
  | emap | untrained (mean E rows) | 5.572 | 3.173 | 2.399 | 52.3 / 65.3 / 75.3 / 81.9 % |
  | ctx | untrained (mean E rows) | 5.626 | 3.151 | 2.475 | 51.5 / 68.4 / 78.7 / 84.8 % |
  | any | the flat marginal, log Σ_{v∈g} e^{l_v} | 4.047 (= flat) | 2.144 / 1.648 / 1.572 | 1.904 / 2.399 / 2.475 | cur 50.5 / 65.2 / 78.8 / 87.1 %; emap 65.1 / 76.3 / 84.2 / 89.0 % |

  Paired over the same positions, emap minus current with both proxy-trained: total **+0.657 ± 0.008** (± 0.033 over
  the 30 windows). The within-group term alone is +0.495 ± 0.009, and the group term is worse too (+0.16). Ctx minus
  current: +0.618 ± 0.008, within +0.571. The untrained rows reproduce the earlier finding (emap's groups are much
  easier to pick from mean rows: −0.89 total). Training the scorer removes that advantage, and the within-group cost
  remains. The flat-marginal rows show the trade directly: with p(g) the sum of the flat probabilities, the total is
  the flat loss for every map, so a map moves loss between the terms and no more. Two-level training is what puts the
  model 0.67 below the flat softmax of the same E.
- **The confound, and the answer.** E was trained by the current map's within-group softmax for 47.6k steps, so its
  rows separate a token from its own group's 728 members and from no one else. A new map puts together tokens whose
  rows were never contrasted. That is the +0.5 within-group cost, so this test cannot say what a map from E rows would
  give a model trained on it from the start. What it does say: **don't switch next6 (or any trained model) to a new
  map**, because the cost is ~0.6 nats (bytelevel/'s mid-training regroup on token rows above: +0.04-0.06 after
  recovery). The 71.5 % recall was a group-term-only artifact. The next pretraining's map would be chosen before
  training, where E has no map yet. Next6's E rows (or states) are a candidate basis there, but this measurement gives
  no evidence that they beat context vectors. The bytelevel proxy found context vectors best at every V. So keep the
  current procedure. Building from next6's states with enough positions (the old map used 12M) is the like-for-like
  variant if the map is redone. A clean test of an E-based map needs a model trained on it, for example a short
  next-pile run on each map at equal steps. Fine-tuning only grp on next6 is not a fair test, because E still carries
  the current map.
- **If a grp-only fine-tune is wanted anyway** (it is GPU work, not run here): `hybrid_int_train train RUN
  from=runs/next6/step_47616 groups=NEWMAP lr_layers=0:0,1:0,...,11:0 lr_E=0 lr_proj=0 lr_gains=0` (lr_grp left at 1)
  freezes everything but grp bit for bit. The spec shows it: in tern/intref_hybrid.py with tensor lr 0, srm's step
  L and the decay are 0, so the master P is unchanged. Trit E's eta, gamma and escale become 0, so with gamma 0 an
  accumulator ≤ 2 levels never crosses the flip threshold and is rewritten to itself. A two-level trit-E model, 6
  normal steps then 6 frozen ones, changed only grp and grp.e, and no trit accumulator moved. Two things still
  differ from a pure grp step. The optimizer state (srm momentum, normalizers) of the frozen tensors still moves,
  which is harmless. The global gradient clip still sums every tensor's gradient, so grp's steps are clipped by the
  whole model's gradient norm. One edge case: a zero-lr srm step would still rescale a row whose 0 < max |P| < 8129
  (P doubled, e halved, which changes the int8 copy). step_47616 has no such row in any matrix (checked), so the
  freeze holds there. The trainer equals the spec bit for bit for lr multipliers (tests/test_hybrid_lr_mult.py), but
  no test covers multiplier 0. It has to be a new run: `from=` with `groups=` takes the new map, while a resume keeps
  the run's map. Its grp should start from the new map's mean rows (intref_head2.init_grp), not from the state's
  rows, which belong to the old map. Check what `from=` does with grp first.

    uv run python scripts/research/groupmap.py dump runs/next6/step_47616 200 30   # 6 min, 3.9 GB
    uv run python scripts/research/groupmap.py maps runs/next6/step_47616          # k-means, 1.7 GB
    uv run python scripts/research/groupmap.py scores runs/next6/step_47616        # 3 min, 3.1 GB
    uv run python scripts/research/groupmap.py train runs/next6/step_47616 steps=1200 lr=0.0001 l2=0.01
    # -> runs/groupmap_next6/result.json

- Test first: small models with 3^10 vs 3^11 on the same compute (nats per byte, speed) before a large run.
- A trit-alphabet BPE (bytes as 6 trits, merges over 3 symbols) was considered and set aside: it rebuilds bytes in
  its first merges and ends up equivalent to byte BPE.

## Block diffusion alongside next-token prediction

Train the model as both an autoregressive and a masked block-diffusion model (BD3-LM; the trainer's `mixed=2`:
every other step diffuses 16-token blocks, docs/diffusion.md), from the start of pretraining rather than as a
fine-tune. pile5 (60M tokens from postv4) did it as a fine-tune: the next-token loss kept improving (2.723 -> 2.316
on pile-v5) and the diffusion bound reached 3.387 (gap 1.07 nats; published block-diffusion models at block 16 come
within a few tenths, trained as diffusion models from the start and much longer). Whether diffusion helped the
next-token mode is not measured (no next-token-only control).

- Uses: parallel drafting (a block in a few denoising steps), and self-speculative decoding: diffusion drafts a
  block, the next-token mode checks it in one pass (one model; the decoder is dispatch-bound, so checking 16 tokens
  costs about one step).
- Expected side effect: masked prediction in every direction is reported to ease the reversal curse ("A is B" ->
  "B is A"; LLaDA 2025). Test: forward vs reversed fact questions, pile5 against postv4.
- Revision in the sampler: remasking low-confidence filled tokens (ReMDM 2025) lets the diffusion mode correct
  itself; a sampler change, no retraining.
- Alternative: Parallel Language Model steps (`dmode=plm`, [plm.md](plm.md)) train the next-token loss on every step
  and a parallel decoder fed the sampler's own random numbers. At d64 they cost +0.004 / +0.057 nats of next-token
  loss (β 2 / 1) where `mixed=2` bd3 cost +0.234 at the same steps; the decoder itself is weak at that size (R 1.24-1.42).

## Self-correction

- In-text corrections in reasoning traces: traces with injected slips (a wrong digit, a dropped carry) that a check
  catches, then redo. Evidence that it is needed: pile5's CoT exact match fell from postv4's 77 % to 44.5 % (200
  held-out problems): it switched to the pile's newer trace format (spell, column digits, check), whose column
  alignment it gets wrong ("6508 + 11" adds the 1s to the wrong columns), and whose check always "passes" (in the
  data every check is correct, so the model learned to write a passing check, not to verify: "check : 11 - 6 =
  105"). Training data needs failing checks followed by a redo; aligned columns (leading zeros) would also help.
- A backspace token `<|back|>` (reserved id 9; ids 9-16 are free, 8 is the diffusion mask): `wrong token, <|back|>,
  right token`, the wrong token with loss mask 0 (SequenceMatch, Cundy & Ermon 2023). Errors to inject: exact ones in
  generated traces, and the model's own confident mistakes on text (its argmax where it differs from the data). The
  decoder pops the token and shortens the K/V cache by one. Keep corrupted examples to ~5-10 %.
- Data: self-generated traces with corrections, `<|back|>` examples, search traces with backtracking (countdown,
  logic grids, mazes; Stream of Search, 2024), and public sets with real mistakes (PRM800K, Math-Shepherd; grammar
  correction: JFLEG, W&I+LOCNESS, C4_200M; bug-fix commits); ~3-5 % of the pile.
- Later: RL on final-answer correctness (the planned GRPO port) rewards checks that actually catch errors.

## What was built (2026-10-21): data/next-pile, the next pretraining corpus

`phase0/next_pile.py` (stages text, tokenize, followers, build; each resumable) with the synthetic generators in tern,
`examples/next_synth/main.tern` (`arith.tern`, `search.tern`, `recall.tern`; interpreted and compiled write the same
bytes). 1,300,269,765 train tokens (1266M trained targets), 2.05M mixed valid tokens, uint32 ids of the 3^11 tokenizer;
6.6 GB of token + mask files (plus 5.6 GB of per-source token / text caches in tok/ and text/). Rebuild: docs/web_data.md
"The next pile". The build took ~25 min on 4 workers (tokenizing ~5.6 GB of text), the final mix 2 min at 4 GB peak.

| group | sources | share | tokens |
|---|---|---:|---:|
| web | FineWeb-Edu 24.0 %, Cosmopedia 9.0, Wikipedia (en) 6.5, TinyStories 1.5 | 41.0 % | 533M |
| code | Python 14.0 %, tern 0.18 | 14.2 % | 184M |
| math | FineMath 4+ | 13.0 % | 169M |
| books | Gutenberg, whole books (median 77k tokens) | 6.5 % | 85M |
| multilingual | Wikipedia es / fr / de / pt / it 1.2 % each, Europarl 1.0 | 7.0 % | 91M |
| chat | SmolTalk (data/mix), loss on the assistant turns | 5.0 % | 65M |
| pile-v5 replay | its specialized sources (reasoning, chat, dictionaries, translation, tern pairs, textbooks) | 6.0 % | 78M |
| reasoning | phase0/cot_data.py problems (half spelled) | 0.6 % | 7.8M |
| self-correction | `arith.tern` traces | 3.0 % | 39M |
| search | `search.tern` traces | 1.0 % | 13M |
| recall | passkey 0.9 %, MQAR 0.8, book questions 1.0 | 2.7 % | 35M |

- **Repeats** (train tokens / unique tokens): at most 2x; pile-v5's sources 1.94x (40M unique), tern 1.77x, FineWeb-Edu
  1.22x, Gutenberg 1.09x, the multilingual ones 1.03-1.10x; Python (0.77x), FineMath (0.71x), TinyStories (0.60x) and
  chat (0.95x) are not used up. pile leaves out pile-v5's image (no feature rows in a text corpus), books, pretrain and
  python (spans of sources here whole) and tern_code (= the tern source).
- **Long documents** are kept whole (no source is cut into windows): 27,676 train documents of >= 4096 tokens, 298M
  tokens (long_docs.npy: [start, length], to draw a 4-8k phase's windows from): the books, long web / math pages, and
  the recall documents.
- **Masks** (train.mask.bin, valid.mask.bin; the trainer reads them): chat-template documents train their assistant
  turns (chat_mask), text documents every token, and every token right before a `<|back|>` is 0. 97.4 % of the tokens
  are trained targets.
- **Self-correction traces** (`arith.tern`): add, subtract, multiply by one or two digits, two-step word problems.
  Numbers are aligned with leading zeros and added by columns (`align in 5 columns : 06508 + 00011 . col 1 : 8 + 1 = 9
  , write 9 . ...`); every result is checked by recomputing it another way: a sum by column subtraction, a difference
  by column addition, a product by one digit by long division (`19 / 4 = 4 r 3`), a product by two digits by the
  swapped product (b x each digit of a, the partials added). The check prints what it got and what it wants, digit for
  digit (`get 06508 , want 06508 : ok`). 40.2 % of the traces have a slip in the forward pass (a wrong column result, a
  dropped carry or borrow, b aligned to the left, a partial product not shifted); the check then computes a different
  value and fails (`: wrong . redo`), and the step is redone and checked again (10 % of the slipped ones slip again on
  the redo). Clean traces' checks pass because the results are right. 12 % carry an exact `<|back|>` correction
  (`15 - 7 = 1<|back|>8`). tests/test_next_pile.py re-verifies every column fact, division step and check in Python.
  Median 463 tokens per trace.
- **Backspace in text**: 6 % of the documents of the text sources (79,506 documents, 4.3 % of all) get 1-3 errors
  (more in longer documents): `prev WRONG <|back|> right`, WRONG drawn by count from the 8 most frequent followers of
  prev (tok/followers.npz, 794k pairs counted on 3M tokens of each source; never the right token), masked out. With
  the traces' corrections: 92,864 `<|back|>` in train. valid_backspace.bin: FineWeb-Edu's held-out documents with the
  same errors. Not built: errors from the model's own confident mistakes (its argmax where it differs from the data):
  that needs a forward pass of a trained model over the documents, a later step with the next model.
- **Search traces** (`search.tern`): countdown (4 numbers, a reachable target; 35 % the 24 game), mazes (perfect
  mazes of 3-6 x 3-6 cells), 4x4 sudoku (unique solution); depth-first, closest results / moves toward the exit
  first, `back to ...` / `dead end` when a branch fails, then the solution and its check. 77 % of the traces back up at
  least once (the rest kept at 1 in 4).
- **Recall** (`recall.tern`), 1k-8k tokens (median ~4.5k, p10 ~1.8k, p90 ~7.1k): pass keys planted at random depths
  in real filler text (FineWeb-Edu, Wikipedia, Cosmopedia), one key or 2-5 keys for named locks, asked at the end;
  MQAR (8-120 key : value pairs, filler, then 4-16 of the keys asked in another order; 30 % with the list in two
  halves); Gutenberg passages (whole paragraphs) followed by a question on a sentence from their first 30 %: how it
  goes on, the sentence after it, or which of two sentences (one from another book) appeared.
- Known: the tern source's one file that writes the literal string `<|reserved_0|>` tokenizes it as id 7 (2
  occurrences in train). Of the public sets with real mistakes (PRM800K, Math-Shepherd, grammar correction), none is
  in yet.

## Data for the next run (fresh tokens)

**Status: built at 2B (2026-10-30): data/next-pile2, 2,001M train tokens; actuals in "Built: data/next-pile2"
below, the build record in docs/web_data.md "next-pile2".** runs/next6 trained 1,300,271,104 tokens, one full pass
over data/next-pile (1,300,269,765 train tokens). The next pretrain continues from runs/next6-l8/step_03973 (d768,
12 layers, 225M parameters, the same 3^11 tokenizer), so next-pile again would be a second epoch. It also gets long
context stages (8k, then 32k), which need documents of >= 8k and >= 32k tokens and recall data at those lengths.
This section measures what is left, proposes a mix (fresh tokens, replay, long documents, recall, self-correction),
ties the budget to throughput, and lists the licenses and the build.

### How it was measured

- **Used:** next-pile's `meta.json` per source (train tokens, unique tokens, repeat) and the files each source's text
  came from (`data/mix/text/<source>.json`): FineWeb-Edu shards 0-4 of 1,823; python-edu shards 0-1 of 27; FineMath
  4+ shards 0-1 of 64; Cosmopedia v2 part of shard 0 of 104; Wikipedia (en) part of shard 0 of 41; Gutenberg shards
  0-1 of 52 (752 books); one shard per Wikipedia es / fr / de / pt / it; SmolTalk one of 6 magpie-ultra shards.
- **On disk, unused:** the downloaded parquet files' text (pyarrow, every row) minus what data/mix/text took, and the
  documents of `data/mix/text` that next-pile's seeded pick left out (unique minus trained tokens, for the sources
  under 1x). Text to tokens with each source's measured bytes per token (text bytes / next-pile tok tokens:
  FineWeb-Edu 4.81, Cosmopedia 5.57, Wikipedia 4.36, python 3.77, FineMath 3.54, Gutenberg 4.17).
- **Upstream:** the Hugging Face API's file sizes (no download) times the measured text / parquet ratio of the shard
  on disk (FineWeb-Edu 2.70, Cosmopedia 1.20, Wikipedia 1.67, python 2.02, FineMath 1.86, Gutenberg 2.5).
- **Document lengths:** next-pile's per-source token files (`tok/train.<source>.bin`, every document) for the sources
  in it; for new sources, the first 4-15 MB of one file streamed (79 MB in all, nothing kept), tokenized with
  data/next/tokenizer.json (HF tokenizers; 4.37 bytes per token on gutenberg.valid vs 4.17 measured by the tern
  encoder on train, close enough for shares). Common Pile's `comma_v0.1_training_dataset` cuts books into ~30k-token
  pieces (pre-1929 books: median 27k, p90 31k); its `*_filtered` sets keep them whole (median 46k): use those.
- **Disk:** 484 GB free on /Volumes/PRO-G40 (1.8 TB, 75 % used).

Share of a source's tokens in documents of >= 8k / >= 32k tokens (measured):

| source | docs >= 8k | tokens in docs >= 8k | tokens in docs >= 32k | median doc | sample |
|---|---:|---:|---:|---:|---|
| Gutenberg (next-pile) | 98 % | 99.9 % | 96 % | 77k | all 752 books |
| pre-1929 books (Common Pile, filtered) | 81 % | 99 % | 91 % | 46k | 94 books |
| DOAB open-access books (Common Pile, filtered) | 18 % | 93 % | 79 % | 0.7k (front matter, sections) | 563 docs |
| arXiv papers (Common Pile) | 83 % | 95 % | 27 % | 15k | 667 papers |
| peS2o (Common Pile) | 25 % | 44 % | 0 % | 5.9k | 922 papers |
| PubMed Central (Common Pile) | 53 % | 75 % | 2 % | 8.6k | 748 papers |
| FineMath 4+ (next-pile) | 1.6 % | 19 % | 5.5 % | 0.8k | all |
| Wikipedia en (next-pile) | 1.4 % | 15 % | 1.0 % | 0.7k | all |
| FineWeb-Edu (next-pile) | 0.9 % | 13 % | 1.9 % | 0.6k | all |
| stack-edu, permissive licenses (Common Pile) | 0.1 % | 16 % | 9 % | 0.3k | 4,255 files |
| python-edu files (next-pile) | 0.1 % | 3.7 % | 0.4 % | 0.2k | all |
| python-edu, files joined per repository | 0.1 % | 6 % | 2 % | 0.4k | 4,000 repos of shard 2 |
| Wikipedia es..it (next-pile) | 0.3-0.5 % | 5-8 % | 0-0.9 % | 0.3-0.5k | all |
| Cosmopedia, TinyStories, chat, pile-v5, Europarl | 0 | 0 | 0 | | all |

Long code is the scarce kind. python-edu's files of one repository are spread over the 27 shards (60k files of shard 2
come from 32,569 repositories, 1.8 files each), so joining them per repository makes almost no long documents. The
long code that exists is long single files: stack-edu's documents of >= 8k tokens (16 % of its tokens).

### What is left, and the proposal

Tokens are of the 3^11 tokenizer. "Fresh upstream" is what the dataset holds beyond what next-pile took; "on disk" is
the part of it already in data/ (no download). Proposed: fresh tokens per budget (the run's total is 1B / 2B / 3B with
25 % replay, below).

| group | source | license | fresh upstream | fresh on disk | proposed 1B | 2B | 3B |
|---|---|---|---:|---:|---:|---:|---:|
| web | FineWeb-Edu (karpathy/fineweb-edu-100b-shuffle) | ODC-By 1.0 (+ Common Crawl terms) | ~95.6B | 53M (shard 5) | 160M | 320M | 480M |
| web | Cosmopedia v2 (HuggingFaceTB/smollm-corpus) | ODC-By (Mixtral-generated) | ~26B | 145M (rest of shard 0) | 45M | 90M | 135M |
| web | Wikipedia en 20231101 | CC BY-SA 3.0 / GFDL | ~4.2B | ~70M (rest of shard 0) | 50M | 100M | 150M |
| code | python-edu (Avelina/python-edu-cleaned) | ODC-By; files under their repos' licenses | ~3.0B | ~170M (shard 2, 118M; unpicked 54M) | 60M | 120M | 180M |
| code | stack-edu, permissive files (common-pile/stackv2_edu_filtered): the >= 8k files + a short sample | per file: MIT, Apache-2.0, BSD, ISC (attribution) | ~64B (~10B in files >= 8k) | 0 | 40M | 80M | 120M |
| math | FineMath 4+ (HuggingFaceTB/finemath) | ODC-By | ~9.3B (+ InfiWebMath-4+ ~10B) | ~130M (shards 0-1) | 75M | 150M | 225M |
| math | arXiv papers (common-pile/arxiv_papers_filtered) | CC BY / BY-SA / CC0 per paper (attribution) | ~6.1B | 0 | 35M | 70M | 105M |
| books | Gutenberg (manu/project_gutenberg, en) | public domain in the US (PG headers stripped) | ~7.0B | ~145M (~1,600 books of shards 0-1) | 70M | 140M | 210M |
| books | pre-1929 books (common-pile/pre_1929_books_filtered; HathiTrust / IA scans) | public domain | ~10.5B | 0 | 40M | 80M | 120M |
| books | DOAB open-access books (common-pile/doab_filtered) | CC BY (a few CC BY-SA) | ~3.0B | 0 | 15M | 30M | 45M |
| multilingual | Wikipedia es / fr / de / pt / it 20231101 | CC BY-SA 3.0 / GFDL | ~7.3B | ~330M (rest of the 5 shards) | 30M | 60M | 90M |
| chat | SmolTalk (magpie-ultra, rewrite, summarize, constraints, self-oss-instruct, everyday) | Apache-2.0; self-oss-instruct ODC-By | ~0.35B | ~45M | 30M | 60M | 90M |
| chat / reasoning | pile-v5's raw sources: TinyGSM, NuminaMath-CoT, CoT-Collection, UltraChat 200k, smol-smoltalk | MIT, Apache-2.0, CC BY 4.0, MIT, Apache-2.0 | ~3B+ | ~0.4B (data/raw-pile/hf; pile used 40M) | 20M | 40M | 60M |
| self-correction | `arith.tern` traces, new seeds | generated (this repository) | unlimited | | 20M | 40M | 60M |
| self-correction | `search.tern` traces, new seeds | generated | unlimited | | 6M | 12M | 18M |
| self-correction | PRM800K (tasksource/PRM800K = openai/prm800k): rated steps, a wrong step then the redo | MIT | ~0.1B | 0 | 8M | 15M | 23M |
| self-correction | CommitPackFT (bigcode/commitpackft) Python (+ JS / Markdown for 3B): old code, message, new code | MIT (commits of permissively licensed repos) | ~35M Python, ~0.4B all | 0 | 12M | 25M | 37M |
| reasoning | `cot_data.py` problems, new seed | generated | unlimited | | 4M | 8M | 12M |
| recall | `recall.tern` 1k-8k (passkey, mqar, bookqa), new seeds | generated | unlimited | | 12M | 25M | 37M |
| recall | `recall.tern` 8k-32k (the same kinds, longer filler; generator change below) | generated | unlimited | | 18M | 35M | 53M |
| | **fresh** | | | | **750M** | **1.5B** | **2.25B** |
| replay | next-pile train documents, without its generated sources | as next-pile | (1.3B, 1 epoch so far) | 1.19B | 250M | 500M | 750M |
| | **total** | | | | **1.0B** | **2.0B** | **3.0B** |

- **Not proposed, and why.** Math-Shepherd: no license stated, and it is built on GSM8K / MATH train questions (GSM8K
  is reserved for post-training and eval). JFLEG: CC BY-NC-SA 4.0 and only dev / test sets. C4_200M (CC BY 4.0): no
  copy with the files on the hub, it would have to be rebuilt from C4; the `<|back|>` injection in text (6 %) covers
  the same skill. peS2o / PubMed (ODC-By / CC): long-ish papers, but arXiv covers the kind at a smaller download.
  Library of Congress books (public domain, ~8.2B): OCR noisier than the pre-1929 set. institutional-books-1.0: gated,
  with use terms. TinyStories (430M left on disk) and Europarl (~130M on disk): low value per token; their next-pile
  copies come back through replay. ScienceQA (CC BY-NC-SA, in pile-v5): leave out of fresh data if a public release
  is wanted.
- **Contamination checks in the build:** drop the 14 held-out Gutenberg books and every text of `data/tasks` (the
  next_recall_* evaluations, LAMBADA, BLiMP, facts) by hash and 13-gram overlap; leave out PRM800K's MATH500 problems
  and any GSM8K-derived item of the pile-v5 raw sources (as pile-v5 did); dedupe pre-1929 books against Gutenberg by
  normalized title + author and 13-gram MinHash (the same works, other scans).

### How much replay, and why it is fine

Muennighoff et al. 2023 (Scaling Data-Constrained Language Models) found up to ~4 epochs of repeated data nearly as
good as unique data (the value of a repeated token decays with the number of passes and is negligible past ~16).
Continual pretraining (Ibrahim et al. 2024) needs some replay of the old distribution to avoid forgetting: ~5 % for a
small shift, ~25 % for a large one. Here the shift is moderate (more books, papers, long windows), so **25 % replay**
of next-pile, drawn as whole documents in its own shares (without its generated sources, which come fresh with new
seeds). The epoch cap that matters: **at most 4 passes over any document across next6 and this run.** next-pile's
most repeated sources are pile-v5's (1.94x), tern (1.77x) and FineWeb-Edu (1.22x); a 25 % replay of a 2B run takes
42 % of next-pile, so a pile-v5 document reaches ~2.75 passes in expectation, the rest under 2. At 3B (63 %) it is
~3.2, still under 4. Replay beyond ~35 % of the run would buy nothing that fresh data does not, since fresh data is
not the limit (FineWeb-Edu, Cosmopedia, FineMath, books are 10-100x what any budget here needs).

### Long documents and recall at 8k and 32k (2B)

| source | proposed | in docs >= 8k | in docs >= 32k |
|---|---:|---:|---:|
| Gutenberg | 140M | 140M | 134M |
| pre-1929 books | 80M | 79M | 73M |
| DOAB books | 30M | 28M | 24M |
| arXiv | 70M | 66M | 19M |
| stack-edu (60M of files >= 8k, 20M short) | 80M | 60M | 34M |
| FineWeb-Edu | 320M | 42M | 6M |
| FineMath | 150M | 29M | 8M |
| Wikipedia en / es..it | 160M | 19M | 1M |
| python-edu | 120M | 4M | 0.5M |
| recall 8k-32k | 35M | 35M | (every document fits a 32k window) |
| replay (next-pile: 14.1 % / 7.5 % of its tokens) | 500M | 70M | 38M |
| **total** | **2.0B** | **~570M (29 %)** | **~340M (17 %)** |

Books are ~50 % of the >= 8k and ~75 % of the >= 32k tokens (replay's Gutenberg included); arXiv and stack-edu give the rest its variety (ProLong, Gao et al. 2024: long
code and books as the long sources, with ~40 % short high-quality data kept in). For 1B and 3B the long tokens scale
with the budget (~285M / ~170M at 1B; ~860M / ~510M at 3B).

The stages, for 2B: **S8**, 8192 x 1, 1.8B tokens (219,727 steps): windows `long=0.30` (540M tokens from the ~570M in
documents >= 8k: about one pass), `recall=0.03`, books at most 35 % of the long windows, the rest the packed mix.
**S32**, 32768 x 1, 0.2B tokens (6,104 steps): `long=0.60` from documents >= 32k (120M of ~340M), `recall=0.10` (the
8k-32k recall documents, `recall_min=8193`), books at most 50 % of the long windows (their natural share is ~75 %),
mix 0.30. The 1B / 3B runs keep the 90 / 10 split. Recall share of the whole run: ~3 % (60M), the 32k stage 10 %.
Self-correction share: ~5 % of the fresh tokens (traces, search, PRM800K, commits) plus the 6 % `<|back|>`
injection in text documents, as in next-pile (the doc's ~3-5 % target).

### Budget, time and disk

At 3,144 tok/s (8192 x 1, 8 global heads, M4 Pro GPU; "How many global heads" above). (The measured 32k / 16k memory,
rates and days are in "32k dry run (measured)" below: ~8-9 days for 2B, and 32k needs `layer_recompute=1`.) The 32k
throughput was not measured: the cost model of docs/globalheads.md gives 124M vs ~105M MACs per token at 32k vs 8k (the 8 global heads'
attention grows with T, the rest does not), so ~2,650 tok/s; the memory of a 32768 x 1 training step is not measured
either (L8's 8192 x 1 peaked at 7.7 GB), and a dry run should come first.

| budget | S8 (8k) | S32 (32k) | days (8k at 3,144, 32k at ~2,650 tok/s) | days if all at 8k | downloads | disk (downloads + text + tok caches + train.bin / mask) |
|---|---|---|---:|---:|---:|---:|
| 1B | 0.9B | 0.1B | **3.8** | 3.7 | ~2.2 GB | ~14 GB |
| **2B (suggested)** | 1.8B | 0.2B | **7.5** | 7.4 | ~3.4 GB | ~26 GB |
| 3B | 2.7B | 0.3B | **11.3** | 11.0 | ~5.5 GB | ~39 GB |

Evaluations add a few percent. All three fit the 484 GB free many times over. 2B is the suggested middle: 8.9
more tokens per parameter on top of next6's 5.8 (1.3B over 225M), about one pass over every long document, and a
week of the GPU. 1B is the minimum that gives the 32k stage its ~100M tokens with an 8k stage worth having; 3B is
worth it only if the 2B run's loss is still falling at the end of S8.

Downloads for 2B (the rest is on disk): FineWeb-Edu shards 6-11 (0.56 GB), Wikipedia en shard 1 (0.42 GB), FineMath
4+ shard 2 (0.29 GB), SmolTalk magpie-ultra shard 1 (0.23 GB), one file each of stackv2_edu_filtered (stack-edu-0094,
0.47 GB: ~370M tokens, of them ~59M in files >= 8k), arxiv_papers_filtered (arxiv-papers-0007, 0.21 GB: ~210M
tokens), pre_1929_books_filtered (public_library_1929_dolma-0025, 0.32 GB: ~200M), doab_filtered (doab-0004, 0.26
GB: ~230M), commitpackft data/python (0.14 GB), PRM800K (0.48 GB).

### 32k dry run (measured, 2026-10-30)

The question was what the plan above only estimated: the 32k stage's step memory and tok/s, and the real day count
for 2B. Setup: the compiled trainer on the GPU (M4 Pro, 24 GB) from runs/next6-l8/step_03973 with the next run's
options (G8a layout, `lr=268435` as the true peak, the step lrs shaped by `decay_tokens=`, `mixed=4 dlen=4096`,
`etrit=1`, `qlevels=4`, `attn=recompute`, YaRN to the window over 1024). The windows: `long_starts` on data/next-pile
at 32768 (`long=0.60 recall=0.10 cap=gutenberg:0.50 recall_min=8193`: 962 documents of >= 32k tokens, 602 of them
Gutenberg, and 109 recall documents of 8k-32k), runs/dryrun32k/s32_starts.npy; the 8k runs used the global-heads
study's windows. Outputs, scripts and memory logs: runs/dryrun32k/ (`run.sh`: one GPU job under runs/gpu_hold, a
1-2 s watchdog that kills the run below 20 % `memory_pressure` free).

**What was found first: the trainer refused 32k.** Its bounds stopped at T <= 8192, B·T <= 16384. They now admit
T <= 32768, N <= 2^15 (every N- and T-dependent bound of `tern/intref_hybrid.Cfg` rechecked; the cube's dW product
sets N's limit at 9.008·10^18 < 2^63; docs/integer_hybrid.md "Long windows"). This is a check only, so existing
shapes compute what they did. Tests: the compiled GPU trainer against the spec at 2 × 9216 and 4 × 8192.

**Memory.** The process footprint (`/usr/bin/time -l`'s "peak memory footprint", `top`) leaves out most of the
memory Metal wires for the trainer's buffers. L8's "7.7 GB at 8192 × 1" was this footprint. The wired-pages delta
(`vm_stat`) and the drop of `memory_pressure`'s free share measure it better:

| run (G8a, next run's options) | wired delta (peak) | min free | footprint | tok/s (step 10, cumulative) |
| --- | --- | --- | --- | --- |
| 4096 × 1 | 7.2 GB | 23 % | 4.7 GB | |
| 4096 × 1, `layer_recompute=1` | 5.9 GB | 39 % | 4.6 GB | |
| 8192 × 1 | 8.8 GB | 22-27 % | 5.8-7.7 GB | 3,025 (a quiet moment; ~1,800-1,890 while other agents loaded the Mac) |
| 8192 × 1, `layer_recompute=1` | 7.0 GB | 34-40 % | 5.3-6.0 GB | 2,476 (-18 %) |
| 16384 × 1 | — | **17 %, setup aborted twice** (swap +0.9 GB) | | |
| 16384 × 1, `layer_recompute=1` | ~6-9 GB | 25-37 %, dips to 18 % (another process's +4 GB) | 5.4 GB | 1,748 (contended) |
| 32768 × 1 | **~18.4 GB, extrapolated** (0.39 MB per row); not run | | | |
| 32768 × 1, `layer_recompute=1 attn_chunk=32` | **~13 GB, extrapolated** (0.27 MB per row); held for a quiet window | | | ~1,100, extrapolated |

- **32768 × 1 does not fit as it is.** By buffer sizes (ctx / gbufs / bwd_bufs at d768 L12 H8 F80, two-level head)
  a row costs ~455 KB: per-layer activations 21.9 KB × 12 (QKV int32 9.2, the half copies AH 4.6, XM 3.1, KN 1.5, the
  codes, ...), the residual stream 13 × 3 KB, ~99 KB outside the layers (dK̂ / dV̂ int64 limbs 24.6, the cube's half
  copy 25.6, RAW, QH / QT, CT, PART, ...), 54 KB in the backward. That is 14.9 GB at N = 32768, plus 0.74 GB of attention
  chunk scratch and ~3.2 GB fixed: ~18.8 GB, against Metal's recommended working set of 19.07 GB on this Mac. The
  measured slope gives ~18.4 GB.
- **`layer_recompute=1`** (new, off by default; docs/integer_hybrid.md): one shared set of per-layer buffers, and the
  backward reruns each layer's forward from its kept input. The integers are the same: next6-l8's step 10 (loss
  3.937742684513695, gmul 39586, sat 483 0 10), val and vald are identical with and without it, and equal the
  prelaunch rw-2x run's. Measured cost -18 % tok/s at 8k. Saving: ~1.8 GB at 8k, ~0.12 MB per row (the buffer sizes
  say up to 0.22: some of the aliased buffers are the CPU path's and never touched on the GPU). `attn_chunk=32` saves
  another ~0.55 GB at 32k (the chunk scratch 0.74 → 0.18 GB).
- **16k fits with it**: about the 8k run's memory, with the free share mostly 25-37 %. 32k with it (~13 GB) leaves
  ~5 GB on a quiet machine (~18 GB usable), right at the 20 % line. It has to be measured in a quiet window; the 16k
  setup went from 77 % to 17 % free faster than a watchdog reacts.
- tok/s here is noisy: other agents (data builds, tests) shared the Mac. The prelaunch binary on rw-2x's exact
  command gave rw-2x's losses to the last digit but 1,886 instead of 3,162 tok/s, so read these as **contended, ~1,850
  at 8k; clean was 3,150** (prelaunch rw-*, 512 steps). From two contended points (8k 2,476, 16k 1,748, both with
  `layer_recompute=1`), per-token time a + b·T extrapolates to ~1,100 tok/s at 32k. The cost model's ~2,650 (above) is
  too optimistic for training: the global heads' backward and the recompute passes grow with T as well.

**Days for 2B** (1.8B at 8k, then 0.2B in the long stage; evaluations add a few percent):

| S8 (1.8B at 8192 × 1, no recompute) | long stage (0.2B) | total |
| --- | --- | --- |
| clean 3,150 tok/s: **6.6 days** | 32k with `layer_recompute=1` at ~1,100 (extrapolated): 2.1 days | **8.7 days** |
| | 32k at the cost model × 0.82 (~2,170): 1.1 days | 7.7 days |
| | 16k with `layer_recompute=1` at 1,748 (measured, contended): 1.3 days | 7.9 days |
| contended ~1,850 tok/s: 11.3 days | 32k ~1,100: 2.1 days | 13.4 days |

So the 2B plan is **~8-9 days on a quiet Mac**, not 7.5. A 16k long stage costs about the same as 32k at the cost
model's rate and fits today. A 32k stage needs `layer_recompute=1` (and `attn_chunk=32`) and a quiet machine.

**Launch lines** (do not run yet; data/next-pile2 and its starts files from the build below; the binary compiled at
main with this change):

```sh
R=/Volumes/PRO-G40/Code/ternary
P=$R/data/next-pile2
B=$R/build/hybrid_int_train       # uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
export TERN_DEVICE=gpu TERN_LINE_BUFFERED=1 TERN_THREADS=2
# lr: one linear decay over 18B tokens (lr_min 0.1), of which this run is the last 2B: 53687 (2x L8's end) -> 29530 at
# the end of S8 -> 26843 (L8's end) at the end of S32; trit E at L8's rate (lr= is the true peak, "lr rewarm" above)
COMMON="head=two groups=$R/runs/next6/groups.npy etrit=1 egamma=0.0005 etau=0.05 efrac=5 elr=0 qlevels=4 data=$P \
    batch=1 attn=recompute window_heads=$R/runs/globalheads/layouts/G8a.npy sinks=1 \
    mixed=4 dlen=4096 dblock=16 mask_id=8 sched=wsd warmup_tokens=0 lr=268435 decay_tokens=18000000000"
# S8: 1.8B tokens at 8192 x 1 (219,727 steps of the 2B schedule's 244,141; stop= writes the last checkpoint)
S8="from=$R/runs/next6-l8/step_03973 from_opt=1 $COMMON starts=$P/s8_starts.npy seq=8192 \
    rope=yarn yarn=8192 yarn_base=1024 tokens=2000000000 seed=71"
caffeinate -s -i nice $B train $R/runs/next7 ${=S8} stop=219727 ckpt_every=4096 >> $R/runs/next7.out 2>&1
# S32: 0.2B tokens at 32768 x 1 (6,104 steps), from S8's end, the same decay continued lr for lr
S32="from=$R/runs/next7/step_219727 from_opt=1 $COMMON starts=$P/s32_starts.npy seq=32768 \
    rope=yarn yarn=32768 yarn_base=1024 layer_recompute=1 attn_chunk=32 tokens=200015872 seed=72"
caffeinate -s -i nice $B train $R/runs/next7-s32 ${=S32} ckpt_every=512 >> $R/runs/next7-s32.out 2>&1
# or the 16k stage (fits today): seq=16384 yarn=16384 tokens=200015872 (12,208 steps), the starts at 16384
```

Before S32: run 2-3 steps of S32's command in a quiet window with runs/dryrun32k/run.sh's watchdog
(`BIN=$B IV=1 TOK=200015872 runs/dryrun32k/run.sh s32-lr1 32768 3 layer_recompute=1 attn_chunk=32`). Not measured
here: 32k's memory and tok/s (extrapolated above), and S32's loss. The schedule's lrs come from `wsd_factor`: run
`hybrid_int_train lr` on S8's sched.npy to check them before launching.

### The build (`phase0/next_pile2.py`; as planned here, the commands as run in docs/web_data.md "next-pile2")

next_pile.py's stages with a new source table and `OUT = data/next-pile2`, plus four things it lacks: a `fetch` stage
(mix_data's `download` over the files listed above), a seen-document filter (drop a document whose token ids'
(length, hash) or text hash is in next-pile's train / valid or `data/tasks`, so on-disk leftovers and new shards are
fresh by construction), a `replay` source (whole documents of next-pile's train.bin with their mask bytes), and
converters for the new formats (Common Pile json.gz, PRM800K steps as `wrong step . check : wrong . redo`, CommitPackFT
as `<old code> message <new code>`). The generators need one change: `recall.tern`'s `target_bytes` takes the length
range from its arguments (now fixed at 1000-8000 tokens), and `long_starts.tern`'s `cap=` and source matching need the
new book sources and `recall_long`. Then, for 2B, with `TERN_THREADS=2 nice` and no training running:

```sh
uv run --with pyarrow python -m phase0.next_pile2 fetch --tokens 2B        # ~3.4 GB into data/next-pile2/raw
uv run --with pyarrow python -m phase0.next_pile2 text --exclude data/next-pile --exclude data/tasks
uv run python -m phase0.next_pile2 tokenize --workers 2                    # ~1.5B fresh tokens; ~2.5 GB per worker
uv run python -m phase0.next_pile2 followers
uv run python -m phase0.next_pile2 build --tokens 2B --replay data/next-pile:0.25 --max-repeat 1 --inject 0.06
uv run python -m tern.compiler examples/long_starts.tern -o build/long_starts
./build/long_starts data/next-pile2 8192 1 219727 71 long=0.30 recall=0.03 cap=books:0.35 \
    out=data/next-pile2/s8_starts.npy
./build/long_starts data/next-pile2 32768 1 6104 72 long=0.60 recall=0.10 cap=books:0.50 recall_min=8193 \
    out=data/next-pile2/s32_starts.npy
```

`--max-repeat 1`: no fresh source repeats within the run (replay is the only repetition). The new recall evaluations
at 16384 / 32768 (`recall_tasks.tern`, from held-out filler and books) go into `NEVER_TRAIN` before the build, so the
seen-document filter keeps them out.

### Built: data/next-pile2 (2B, 2026-10-30)

Train tokens per source, actual vs the 2B column above (the build takes whole documents, at most once each; a source
short of fresh tokens gives its share to FineWeb-Edu):

| source | planned | actual | fresh available | in docs >= 8k | in docs >= 32k |
|---|---:|---:|---:|---:|---:|
| FineWeb-Edu | 320M | 324.9M (+4.8M from the short ones) | 367M | 41.8M | 5.7M |
| Cosmopedia | 90M | 90.0M | 113M | 0 | 0 |
| Wikipedia en | 100M | 100.0M | 130M | 8.5M | 0.5M |
| python-edu | 120M | 120.1M | 175M | 3.9M | 0.4M |
| stack-edu (12 languages) | 80M | 77.1M (all) | 77M | 49.4M | 13.7M |
| FineMath 4+ | 150M | 150.0M | 257M | 29.4M | 9.3M |
| arXiv | 70M | 70.0M | 93M | 67.2M | 20.7M |
| Gutenberg | 140M | 140.7M | 174M | 140.5M | 134.2M |
| pre-1929 books | 80M | 80.1M | 96M | 79.6M | 74.7M |
| DOAB | 30M | 30.0M | 38M | 25.6M | 21.2M |
| Wikipedia es / fr / de / pt / it | 60M | 60.0M (12.0M each) | 72M | 3.5M | 0.1M |
| SmolTalk | 60M | 60.0M | 67M | 0 | 0 |
| pile-v5 raw (UltraChat, smol-smoltalk, NuminaMath, CoT-Collection) | 40M | 40.0M | 41M | 0 | 0 |
| `arith.tern` traces | 40M | 40.0M | 42M | 0 | 0 |
| `search.tern` traces | 12M | 11.8M (all) | 12M | 0 | 0 |
| PRM800K | 15M | 15.0M | 18M | 0 | 0 |
| CommitPackFT Python | 25M | 24.0M (all) | 24M | 0 | 0 |
| `cot_data.py` | 8M | 7.2M (all) | 7M | 0 | 0 |
| recall 1k-8k (passkey 9.0, mqar 8.0, bookqa 8.0) | 25M | 25.0M | 26M | 0.5M | 0 |
| recall 8k-32k (passkey 12.0, mqar 11.0, bookqa 12.0) | 35M | 35.0M | 37M | 34.7M | 0.4M |
| **fresh** | **1.5B** | **1,500.8M** | | | |
| replay (next-pile, without its generated sources) | 500M | 500.3M (25.0 %) | | 77.2M | 42.1M |
| **total** | **2.0B** | **2,001.1M** | | **561.8M (28.1 %)** | **323.1M (16.1 %)** |

- Long shares as planned (~29 % / ~17 %): books (replay's Gutenberg included) are 50 % of the >= 8k tokens and 82 % of
  the >= 32k. The recall 8k-32k documents have a median of 19k tokens (their lengths are uniform over 8,000-32,000
  target tokens), so S32's `recall_min=8193` pool is 1,837 documents; S8 / S32 windows: docs/web_data.md "next-pile2".
- Passes over any replayed text across next6 and this run: at most 4 (517 texts next-pile already held >= 4 times
  are not replayed; 148 short ones were seen > 4 times within next6 already).
- Not as planned: Gutenberg shards 0-1 held only ~600 fresh books (55M tokens), so shards 2-3 were downloaded;
  stackv2_edu_filtered's files are sorted by language (stack-edu-0094 is TypeScript only), so the first ~170 MB of
  one file per language were streamed (11 more languages) and generated / data files dropped, leaving 77M tokens;
  PRM800K's phase 2 (most of it) stops at the first wrong step, so its documents redo the solution from the start.
  Downloads ~4.2 GB (planned ~3.4), disk 29 GB (planned ~26).
- The 16k / 32k recall evaluations (`recall_tasks.tern`) are not in data/tasks yet; when they are written from
  held-out filler and books (next-pile's valid sets, as the 1k-8k ones), they cannot overlap next-pile2's train
  documents, which are all fresh train-side text; the build's evaluation filter would drop any that did.

### next-pile2b: + 113M tokens of multi-turn chat whose follow-ups need earlier turns (2026-11-02)

Why: the demo model (next6-l8) answers follow-ups with its first answer again ("What is its population?" -> "The
capital of France is Paris."; "now make it multiply" -> the add function again). next-pile2 already holds ~105M
multi-turn tokens (SmolTalk, UltraChat leftovers), but their follow-ups rarely depend on the earlier turns.
data/next-pile2b is next-pile2 unchanged (its documents, masks and order; next-pile2 itself is not touched) with three
new chat sources interleaved at seeded random positions (each decile of the run holds 10 % of each new source), not
appended: 2,113,968,845 train tokens.

| source | train tokens | docs | what |
|---|---:|---:|---|
| `ultrachat_mt` | 80.0M | 70,086 | UltraChat 200k train_sft (MIT) conversations of >= 2 user turns, shards 1-2 (pile-v5 / chatraw drew shard 0); none whose first user message (normalized) starts a next-pile2 chat document (chat, chatraw, replay:chat, replay:pile, valid; 238k decoded): 4 dropped |
| `oasst2_mt` | 12.9M | 28,875 | OASST2 (Apache-2.0) threads of >= 2 user turns: every root-to-leaf path, assistant replies in rank order, <= 8 per tree, en/es/fr/de/pt/it, no deleted / review-failed messages; 591 equal to a next-pile2 document (pile-v5's best paths) and 130 within-source duplicates dropped |
| `refer` | 20.0M | 214,369 | `examples/next_synth/refer.tern`: generated dialogues whose later questions are answerable only from an earlier turn |

`refer.tern`'s families (12; 2-5 user turns, 0-2 self-contained distractor turns between the setup and a follow-up,
which then names its topic again, "Back to the list."; ~11 % end with a question about the conversation itself:
the first / previous message, how many so far, "repeat your last answer"): the user's facts (asked back, updated,
never said: "You haven't told me ..."), real countries' continent / language / currency with "its" / "there" and
"What about Spain?", invented towns / planets / companies / characters / countries (details asked back, renamed,
doubled, "one more moon", described again, the original name), the assistant's lists ("the second one", sorted,
another one, remove / replace, which start with B), the user's lists, a Python / JavaScript function edited ("now
make it multiply", rename, three arguments, the other language, hints, docstring, its value on arguments, the first
version again), sentence edits (shorter, past tense, plural, word count), number chains with undo, budgets, weekly
tallies, schedules, rhymes / synonyms ("another one" never repeats). Answers are computed from the dialogue state;
tests/test_next_pile2_add.py re-derives them from the text. Real capitals are never asked: data/tasks/capitals.jsonl
evaluates exactly "The capital of X is", so the capital-then-population pattern uses invented countries.

The new documents are short (all < 8k tokens), so the long shares fall slightly (>= 8k 26.6 %, >= 32k 15.3 %);
chat is 10.1 % of the run (was 5.0 %). The window starts were regenerated with next-pile2's parameters, S8's count
grown by 112.9M / 8192 to 233,509 steps (S32 unchanged at 6,104): to launch on it, `P=$R/data/next-pile2b` and
`stop=233509` in the launch lines above (tokens= for the S8 stage's schedule accordingly). Build record:
docs/web_data.md "next-pile2b".

### next-pile2c: + 59M tokens of conversational QA, code feedback and stacked instructions (2026-11-02)

Why: refer is synthetic and UltraChat / OASST2 follow-ups only sometimes need the earlier turns; three real sources
where they must. data/next-pile2c is next-pile2b unchanged (next-pile2b itself not touched) with four sources
interleaved the same way: 2,173,379,786 train tokens.

| source | train tokens | license | what |
|---|---:|---|---|
| `coqa_mt` | 2.7M | CC BY-SA 4.0 / Apache-2.0 passages | CoQA train, Wikipedia / literature / CNN passages only: the passage, then 10-20 questions that refer back ("Who was he?", "What did they do next?") |
| `quac_mt` | 9.7M | CC BY-SA 4.0 | QuAC train: information-seeking dialogues over a Wikipedia section; unanswerable questions get an honest "The text doesn't say." (varied) |
| `codefb_mt` | 35.0M | Apache-2.0, partly GPT-4 / GPT-3.5 generated | Code-Feedback: code refined over execution results and reviews, >= 2 user turns |
| `smoltalk2_if` | 12.0M | Apache-2.0 (Qwen3 generated) | SmolTalk2 Multi-Turn IF: three stacked verifiable instructions, think traces stripped |

Chat becomes 12.5 % of the run (next-pile2b: 10.1 %); long shares >= 8k 25.9 %, >= 32k 14.9 %. S8 grows by 59.4M /
8192 to 240,761 windows (S32 unchanged at 6,104): `P=$R/data/next-pile2c`, `stop=240761`. The dev splits are held
out as data/tasks/coqa_mt.jsonl (1,279 multi-turn questions, third turn or later), a direct measure of the
refer-back behaviour. Build record: docs/web_data.md "next-pile2c".

## Mixture of experts, as a later growth step (not in the next model's first run)

Each layer's FFN becomes E experts (triadic FFN cubes) and a router (a small int8 matrix) sends each token to the top
k (1 or 2) by integer scores (deterministic; ties by a fixed rule), outputs combined by the router's weights; a
balancing term (auxiliary loss, or DeepSeek's per-expert bias) keeps the experts used evenly. More parameters at the
same compute per token: knowledge capacity, where the small model is weakest (capitals 83 -> 40 over post-training).
At d768: a cube is ~4.9M parameters (59M over 12 layers); 8 experts ~470M FFN parameters (~0.5 GB int8), the same
work per token; decoding reads only the chosen experts.

- Upcycling fits exact growth: start every expert as an exact copy of the trained FFN, so the output does not depend
  on the routing and the model computes the same function (as grow/); training then specializes them (sparse
  upcycling, Komatsuzaki et al. 2022). So: train dense, grow width / depth, then upcycle to experts and continue.
- Fact editing (docs/fact_editing.md) writes facts into FFN cubes; experts give separate places for them.
- Costs: training scatters a batch's tokens across experts (smaller matmuls, gather / scatter kernels: ~512 tokens
  per expert at 4096 x 1 with 8 experts), router balancing and stability to tune, 8x the FFN weights and optimizer
  state in training. A large variable, hence after the next model works, not in its first run.
- Hierarchical experts (a router picks a group, a second router an expert in it: Shazeer et al. 2017; at the extreme,
  PEER's million tiny experts by product keys, 2024; DeepSeekMoE's many small experts plus a shared one): split each
  expert into 3 identical copies behind a 3-way router and the function is unchanged, so experts can grow exactly
  one ternary level at a time (3, 9, 27, ...), routing by n small 3-way decisions as the two-level head chooses
  tokens. At this scale the limit is tokens per expert (4096 tokens over 9 experts ~450 each, over 81 ~50: little
  gradient per expert, many tiny matmuls on a dispatch-bound GPU) and balancing at every level; useful range here
  ~8-27 experts (one or two levels): upcycle to 3 or 9 after the dense model has grown, split further only when the
  experts saturate and tokens per expert stay reasonable.
- Conversions between dense and experts, and which are exact:

  | move | exact? |
  |---|---|
  | dense -> copies as experts (upcycling) | yes |
  | dense -> partitioned experts, all run | yes (the FFN is a sum over its pairs / units) |
  | partitioned, skipping experts whose contribution is exactly 0 | yes, and faster when the codes are sparse |
  | partitioned, skipping small experts | approximate (MoEfication, Zhang et al. 2022; the decoder's `--sparse` per pair) |
  | MoE -> an equal-or-larger dense network | yes: the router compiled into gate layers |
  | MoE -> a smaller dense model | no: distillation (Switch Transformer kept ~30 % of the MoE's gain), or expert merging (mergelab/) |

  MoE -> dense, exactly: the MoE output is sum_e g_e FFN_e(h) with g_e the 0/1 top-1 gate. With integer scores the gate
  is linear layers plus saturating clamps (max(a, b) = b + relu(a - b); a clamped step of an integer difference is an
  exact 0/1), and gating bounded activations is too (g y = relu(y + B(g - 1)) - relu(-y + B(g - 1)) for |y| <= B).
  Put every expert's code projections side by side, gate each expert's y codes, and give the cube a block-diagonal
  structure (each expert's pairs read only its own weights): zeroing one factor removes that expert's whole
  contribution. The result equals the MoE bit for bit (examples/wire/ compiles programs into exact ternary-weight nets
  the same way); it computes every expert (E x the FFN work), so it is a form for the dense tools (grow, fact
  editing, bilinear/, the inspector) and for dense training, not a faster model. A router weight (p x output rather
  than 0/1) is a product of two learned quantities; the cube's pair product could carry it, not worked out.

  Dense -> experts by partition, tested exactly (`scripts/research/moe_split.py`: pile5, 256 held-out tokens, all 12
  layers): splitting the cube's 6400 pairs into 8 random / 16 contiguous / 5 by-x-code groups, each expert returning
  its partial int64 sum and the scale, rounding and residual applied once after the sum, every layer's output and the
  logits are identical to the dense model's; rounding each expert's output separately differs by 2-5 units per layer.
  So any partition is an exact sum-mixture (every expert's weight 1; codes scaled jointly); selecting experts with a
  router is the step that changes the function and has to be trained.
  The triadic FFN's output sum_ij C[:, ij] x_i y_j splits exactly into groups of codes;
  a group with all-zero codes for a token contributes exactly 0, and "which groups have a nonzero code" is itself an
  exact integer router, so skipping those is exact conditional computation. What it buys depends on how many codes
  are exactly 0 per token and how well the nonzero ones cluster. Measured on pile5 (`scripts/research/ffn_sparsity.py
  CKPT data/pile-v5 1024 8`: the exact integer forward, 8 held-out windows of the pile): in every layer 2.3-2.5 % of the
  x / y codes are exactly 0 (|code| <= 1: ~7 %, <= 2: ~12 %), ~4.7 % of the pairs per token, and with 4 to 40 groups
  (clustered by co-zero patterns or random) ~0 % of (token, group) have every code 0. The same share in every layer is
  rounding, not learned sparsity (each token's codes are scaled to max |code| = CQ = 45; ~80 bell-shaped values give
  ~2.2 % zeros): every code is active for every token. So exact skipping saves nothing on this model, approximate
  splitting would need a learned router with a real cost, and upcycling (copies) is the way to add experts. Exact
  conditional computation would need an FFN trained sparse (each token's top-k codes; the transcoder study found sparse
  triadic codes competitive at equal compute, docs/research_status.md): a later model change, not a retrofit.
- Measured (2026-10-27), and a reason to keep this a later step: six expert configurations at d32-d64 on
  fineweb-edu were **all worse than dense at matched active compute**. 3 experts top-2 reached 5.7594 (a trained
  router was worth +0.033 over a frozen one) and top-1 was worse; 6 experts top-1 beat 3 but still trailed dense;
  8 experts top-2 plateaued at train 5.93 against dense 5.77/5.84; fine-grained 16 experts x F=6 top-4 reached
  5.9548 against dense F=12's 5.6549, with the gap *widening* during training. This is what the scaling literature
  predicts -- the dense/MoE crossover sits near 400 tokens per parameter and these runs are at 10-100 -- so it is
  not evidence against upcycling at d768, but it does mean a small-scale rehearsal will not show a win and should
  not be used as the go/no-go.
  Two bugs found on the way, neither visible in a loss curve (PR #158): `route_top2` scored tokens against a buffer
  only the CPU reference path writes, so on GPU every dot product was zero, every score was the balancing bias
  alone, and all 4096 tokens of a batch took the same expert pair, rotating each step; and its count atomic fired
  64x per token. A model trained 123M tokens that way looked entirely normal. If experts are retried, **assert on
  the routing counts, not on the loss**.
- Test when it comes up: upcycle a trained checkpoint (pile5 or the next model) to 4 / 8 experts, top-1, check the
  upcycled forward equals the dense one bit for bit, then continue training against the dense model on the same
  tokens: loss, facts / capitals, step time.

## Looped layers (InfiLoop): not pursued

Small-scale check of looping (docs/infiloop.md, loops/): InfiLoop (arXiv 2610.11570) beats carry-last between
iterations, but at ~1M parameters looping loses to distinct layers at equal compute (1.25 vs 1.19 nats/byte), and
neither from-scratch loops nor an exact (R = 1) retrofit of trained middle layers learn extra multi-hop lookups: the
learned gate switches iterations 2+ off. Not worth a d768 retrofit on this evidence; the open test is a from-scratch
looped model with a loss on every iteration (the paper's deep supervision). In masked diffusion (docs/infiloop.md section 3) a latent
carried between denoising steps collapses past the trained step count (carry-last 0 % at 26 steps); InfiLoop delays
but does not prevent it.

## A matched float baseline

Not a model change but the comparison a paper needs (docs/prior_art.md): the d768 architecture, data and token count
trained in float, to put a number on the integer training's cost at this scale (d192 / d384 matched runs exist).

## Biological sequence data (protein / DNA): decided against for this run (2026-10-24)

A literature check on protein and genomic language models ([bio_models_prior_art.md](bio_models_prior_art.md))
says **keep raw protein and DNA sequence out of the next pretraining corpus**, for two measured reasons:

- **Capacity.** The only direct ablation found (NatureLM, arXiv 2502.07527) shows a **1B** model does *better
  without* general text instruction data on 5 of 8 scientific tasks, while its 8B model is unaffected — mixing text
  and sequence is capacity-dependent, and next6 is 90M non-embedding. Galactica subsampled Swiss-Prot 450× (0.5M of
  227M sequences) "to ensure the model is not overly biased towards learning natural sequences over natural
  language", and found no biologically interpretable attention in the sequences it did keep.
- **Tokenization.** Every variant-effect and per-residue method uses **one token per residue / base**; a 3^11 text
  BPE would merge residues arbitrarily, which destroys stable point-mutation scoring and the exact per-residue
  attribution this repo's lens tooling needs (ProtGPT2, the one large-vocabulary BPE protein model on the ProteinGym
  leaderboard, is 95th of 97).

What to do instead: **reserve four of the free token ids** (9-16 are free; 8 is the diffusion mask, 9 is
`<|back|>`) for `<|prot|>` / `<|/prot|>` / `<|dna|>` / `<|/dna|>`, unused in this run, so interleaving stays
possible later at zero cost. Optionally add a ≤0.3-0.5 % "biology as text" slice (Swiss-Prot annotation records
rendered as text — names, organism, function, keywords, EC, GO, **no sequences**; UniProt is CC BY 4.0), which
costs nothing and needs no vocabulary change. Raw sequences belong in a separate small domain model with its own
per-residue vocabulary; the proposed first experiment (d256, Swiss-Prot, per-residue tokens, `mixed=2`, scored
zero-shot on ProteinGym substitutions against the site-independent 0.359 and ESM-2 35M 0.321 baselines) is sized in
that document. Revisit the mixing decision at ≥1B non-embedding parameters.
