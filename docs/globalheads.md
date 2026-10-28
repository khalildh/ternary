# How few global heads? A retrofit on next6-l8 (2026-10-28)

The question: how many of next6-l8's 36 global attention heads can the next pretraining keep without losing
long-context retrieval? At long context the prefill's cost is set by the global heads (below), so fewer global heads
make 256k cheap. The next pretrain continues from `runs/next6-l8/step_03973` (d768, L12, 8 heads × DH 96; 36 heads
global, 60 local with W 512 and S 1, trained to 8k: docs/long_context_phase.md), so this is a retrofit experiment.
Decision summary: docs/next_pretraining.md "How many global heads".

RESULTS_PLACEHOLDER

## Which heads: measured on the checkpoint

`scripts/research/globalheads.py stats runs/next6-l8/step_03973 8192 16 24` runs the checkpoint's own forward
(localwindow.py's, the trainer's integers) at T = 8192 with its own window layout. It records per-head attention
statistics on 16 long train documents and on 24 recall training documents of 4097-8192 tokens (passkey / mqar /
bookqa). The recall windows start at the document, as the trainer's recall windows do. ~20 min on 2 CPU threads.

- **mass.W**: the attention mass on keys at least W back (W = 512 / 2048 / 4096, sink excluded), as localwindow.py
  `mass` measures it but under the run's layout.
- **copy (far-copy mass)**: take the queries i whose next token continues a bigram that occurs only ≥ 512 keys back
  (some j with tok[j-1] = tok[i] and tok[j] = tok[i+1], i - j ≥ 512, and no such j closer). The score is the mass
  those queries put on those keys j. This is what an induction or retrieval head reads, and a W 512 head cannot.

STATS_PLACEHOLDER

## The retrofit

`scripts/globalheads/retrofit.sh` (copied to runs/globalheads/). Every arm starts from step_03973, switches to its
layout (`window_heads=`, W 512, S 1) and trains 512 steps of 8192 × 1 = 4.19M tokens. It keeps L8's options: the
two-level head, the trit E, qlevels 4, YaRN 8192 / 1024, attn=recompute, block diffusion mixed=4 at dlen 4096. It
also keeps L8's data mix of long 55 % / recall 10 % / mix 35 %, from a new window file
(`long_starts ... 8192 1 1200 63 long=0.55 recall=0.10 cap=gutenberg:0.30 recall_min=4097`: new windows, not L8's).
The optimizer state comes from the checkpoint (`from_opt=1`). The lr runs linearly over L8's own range, 41959 → 26845
(`sched=wsd decay=1 lr_min=0.64`). Every arm sees the same data in the same order. The zero-shot rows evaluate the
checkpoint with the arm's `window.npy` and no training.

Evaluations per checkpoint (GPU, ~16 min): `eval seq=8192` on 262,144 tokens of valid.bin (mixed, masked) and of the
gutenberg / passkey / mqar / bookqa valid files, plus `eval seq=1024` on valid.bin. Loss by position on 8 held-out
books at 8192 (modelbench longctx, `own` tables). The fixed-length recall tasks at 8192: passkey and mqar, 99 items
each, 33 per depth 10 / 50 / 90 %. 32k pass keys (YaRN 32768, pbits auto, depths 10-90) come from PR #180's
`ctx256k_gpu.py` (`scripts/globalheads/scan.sh`).

Arms:

| arm | global heads | per layer |
| --- | --- | --- |
| G36 (control) | next6-l8's 36 | 8 0 1 1 4 3 3 1 0 7 6 2 |
| G18c | top 18 by recall copy | 4 0 0 1 0 0 0 1 0 4 6 2 |
| G12c | top 12 by recall copy: 7.6, 9.0, 9.4, 9.5, 9.6, 10.0, 10.1, 10.2, 10.4, 10.5, 10.7, 11.1 | 0 0 0 0 0 0 0 1 0 4 6 1 |
| G6c | top 6 by recall copy: 9.4, 9.5, 9.6, 10.1, 10.2, 10.4 | 0 0 0 0 0 0 0 0 0 3 3 0 |
| L9-10 | the simple layout: every head of layers 9 and 10 (3 of them local in L8) | 0 0 0 0 0 0 0 0 0 8 8 0 |

## Cost at 256k

A cost model per token of a T-token prefill, in multiply-accumulates (MACs). The model's matrices are qkv 2304 × 768,
o 768², xy 160 × 768 and C 768 × 6400 per layer, plus the two-level head's group row and the target group (729 ×
768): ~90M MACs per token. A global head at position t costs 2 · 96 · t (QK^T and PV). Averaged over a causal T =
262144 prefill that is 25.2M per head per token. A local head costs 2 · 96 · 512 = 0.1M. The integer softmax's
per-score work (max, iexp, sums, rounding) also grows with the number of scores, so it scales the same way.

| global heads | MACs / token at 256k | of which global attention | speedup vs 36 | 256k window (from 40 min at 36) |
| --- | --- | --- | --- | --- |
| 36 | 1002M | 90 % | 1.0× | ~40 min |
| 18 | 551M | 82 % | 1.8× | ~22 min |
| 12 | 401M | 75 % | 2.5× | ~16 min |
| 6 | 250M | 60 % | 4.0× | ~10 min |
| 0 | 99M | 0 % | 10× | (no long-range retrieval) |

The 40 min is next6-l8's measured time per 262144-token window on the M4 Pro's GPU (`ctx256k_gpu.py`, docs/lfm3.md
on PR #180). Below 6 global heads the matrices and the local heads (~100M MACs per token) take over, so each further
head buys little: 6 → 3 is 250M → 175M (1.4×). The K / V cache of the global heads shrinks the same way, 6 / 36 of
today's. At 8k the global heads are a smaller share: training throughput at 8192 × 1 went from 1,931 tok/s (36 global)
to 2,964 tok/s (6 global) in the pilot (12 steps each).

## Smaller QK dimension or shared K / V for the global heads (written only)

**A smaller QK dimension for the global heads (e.g. 96 → 32).** It is retrofittable in principle. Under RoPE a score
is a sum over 48 rotated pairs, q·k = Σ_p ⟨R_p q_p, R_p k_p⟩, so dropping whole pairs keeps the rotation exact. Keep the
k pairs with the largest measured contribution E|q_p||k_p| (on long-range retrieval heads mostly the low-frequency,
nearly position-free pairs), zero the other pairs' rows of the ternary W_q / W_k (exact: rows of zero trits), and keep
the score scale isq(96) so the surviving scores are unchanged. Then fine-tune, as here: ~4M tokens of 8k per arm,
plus a per-head measurement of the pairs. The engineering is the larger part. Every attention path assumes one DH for
q, k and v: the spec, the CPU / GPU trainer kernels (stored, recomputed, the block-diffusion mask), the decoders,
the batched prefill and scan, and qlevels. A split d_qk ≠ d_v means new kernel variants and their bit-exact tests,
on the order of the per-head windows' work (docs/integer_hybrid.md "Local / global attention").

The gain is small. Only QK^T shrinks (96 → 32 MACs per score), PV stays 96, and the per-score softmax work stays.
Global attention's cost falls by about a third at most (192 → 128 MACs per score, less with the softmax). At 6
global heads, 250M → ~200M MACs per token, **~1.25× at 256k**; at 36 global heads ~1.45×. The K cache of the
global heads shrinks 3×. Risk: retrieval heads match on few pairs (the pass key is a sharp, content-addressed match),
so it is plausible that 32 suffices for them, but that is untested. Worth it only after the head count is cut, and
probably not before a fresh pretrain.

**K / V sharing across global heads (GQA / MQA).** It is retrofittable, by the GQA paper's recipe (Ainslie et al.
2023): mean-pool the K and V projections of each group's heads, then uptrain for ~5 % of the original tokens. For
ternary weights the mean is not ternary, so either requantize the pooled rows or start from one head's K / V and
uptrain. Sharing only works within a layer, and next6-l8's global heads are spread 1-8 per layer. With the G6 layout
(3 in layer 9, 3 in layer 10) it is natural: one K / V head per layer serves 3 query heads. The cost is a new kernel
mode (shared K / V rows across query heads; the decoders' cache layout) plus the uptraining, ~5 % of next6's ~1.3B
tokens ≈ 65M tokens ≈ 9-10 GPU hours at 8k.

The gain at 256k *prefill* is ~1.0-1.1×. Each query head still computes all its T scores and its PV product, so the
MACs are unchanged; only K / V loads are shared, which helps a kernel that is bandwidth bound. The gain is in the K /
V cache (÷ 3 for G6 with one K / V head per layer) and in decode at long context, where reading the global heads'
cache dominates (up to ~3× per token for G6's globals). Cutting heads from 36 to 6 already shrinks that cache 6×,
so GQA after the cut is a second-order saving. Risk: retrieval heads in one layer that read different keys (9.4 vs
9.5) must share one key space.

**Order of merit for 256k prefill:** fewer global heads (4× at 6) ≫ a smaller QK dimension (~1.25× on top) > GQA
(~1.0× for prefill, a cache / decode saving only).
