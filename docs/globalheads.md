# How few global heads? A retrofit on next6-l8 (2026-10-28)

The question: how many of next6-l8's 36 global attention heads can the next pretraining keep without losing
long-context retrieval? At long context the prefill's cost is set by the global heads (below), so fewer global heads
make 256k cheap. The next pretrain continues from `runs/next6-l8/step_03973` (d768, L12, 8 heads × DH 96; 36 heads
global, 60 local with W 512 and S 1, trained to 8k: docs/long_context_phase.md), so this is a retrofit experiment.
Decision summary: docs/next_pretraining.md "How many global heads".

## Result

**Keep 8 global heads, chosen by ablation: 2.2, 4.6, 9.4, 9.5, 9.6, 10.1, 10.2, 10.4** (layout G8a). Make the other
88 local with W 512, S 1. After the same 4.2M tokens of 8k training as the control, G8a matches the 36-head control
within noise on every measure: loss at 8k and 1k, loss by position on books, pass key and mqar at 8192. The cost
model puts its prefill at 256k ~3.3× cheaper than 36 heads (about 12 instead of 40 minutes per 262144-token window);
measured 8k training throughput went from 1,993 to 3,144 tok/s. At 6 heads chosen by copy score alone (G6c) a real
cost shows: +0.012 nats, and pass keys 7k back drop from 73 % to 52 %. The two heads G6c lacks (4.6, 2.2) do not copy
themselves; the ablation found them.

Trained arms (512 steps × 8192, `globalheads.py table`; columns are 8k loss on valid.bin, the books, 1k loss, loss by
position on 8 books, the books' paired difference to the trained control, and pass key / mqar at 8192 over 99 items
each, with pass key accuracy at depths 10 / 50 / 90 %: depth 10 puts the key ~7.4k back):

| arm | global | 8k mix | 8k books | 1k mix | books 4-6k | books 6-8k | Δ books vs G36 | pass key | pk 10/50/90 | mqar | tok/s (8k train) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G36 | 36 | 3.0277 | 4.0877 | 3.1096 | 3.8722 | 3.7713 | 0 | 90.9 % | 73/100/100 | 73.7 % | 1,993 |
| G18c | 18 | 3.0374 | 4.0928 | 3.1142 | 3.8832 | 3.7841 | +0.0090 ± 0.0028 | 83.8 % | 58/100/94 | 62.6 % | 2,619 |
| L9-10 | 16 | 3.0378 | 4.0957 | 3.1141 | 3.8894 | 3.7835 | +0.0116 ± 0.0042 | 89.9 % | 76/100/94 | 67.7 % | 2,822 |
| G12c | 12 | 3.0349 | 4.0899 | 3.1130 | 3.8811 | 3.7797 | +0.0066 ± 0.0023 | 91.9 % | 82/97/97 | 71.7 % | 2,943 |
| **G8a** | **8** | **3.0284** | 4.0923 | **3.1087** | **3.8743** | **3.7757** | **+0.0029 ± 0.0026** | **89.9 %** | 76/97/97 | **73.7 %** | **3,144** |
| G6c | 6 | 3.0404 | 4.0975 | 3.1168 | 3.8915 | 3.7826 | +0.0124 ± 0.0038 | 81.8 % | 52/97/97 | 63.6 % | 3,263 |

Zero-shot (the checkpoint with the arm's windows, no training; Δ books against the checkpoint itself):

| layout | 8k mix | 8k books | 1k mix | books 6-8k | Δ books vs as-is | pass key | pk 10/50/90 | mqar |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| as is (36) | 2.9777 | 4.0223 | 3.0577 | 3.7067 | 0 | 92.9 % | 79/100/100 | 68.7 % |
| G18c | 2.9959 | 4.0382 | 3.0622 | 3.7418 | +0.0275 ± 0.0061 | 80.8 % | 82/94/67 | 60.6 % |
| L9-10 | 3.0116 | 4.0487 | 3.0620 | 3.7659 | +0.0387 ± 0.0060 | 57.6 % | 55/82/36 | 59.6 % |
| G12c | 2.9980 | 4.0391 | 3.0622 | 3.7452 | +0.0286 ± 0.0066 | 84.8 % | 85/100/70 | 52.5 % |
| **G8a** | **2.9823** | **4.0319** | **3.0584** | **3.7144** | **+0.0083 ± 0.0014** | **91.9 %** | 82/97/97 | 65.7 % |
| G6c | 2.9975 | 4.0440 | 3.0624 | 3.7483 | +0.0329 ± 0.0063 | 77.8 % | 79/97/58 | 55.6 % |

32k (`scripts/globalheads/scan.sh`: YaRN 32768 tables over 1024, pbits auto = 20 on the global heads, one book,
pass keys at depths 10 / 30 / 50 / 70 / 90 %, through `hybrid_int_gen scan=` on the GPU). Trained arms, 4× past the
training length:

| arm | loss 4-8k | 8-16k | 16-32k | pass keys (distance back: log p) | right | s per 32k window |
| --- | --- | --- | --- | --- | --- | --- |
| next6-l8 as is | 3.052 | 3.937 | 3.976 | 29463 ✗ -5.91, 22926 ✓ -0.32, 16372 ✓ -0.40, 9858 ✓ -1.44, 3316 ✓ -0.73 | 4/5 | 26.8 |
| G36 | 3.102 | 4.008 | 4.045 | ✗ -5.29, ✓ -0.41, ✓ -0.28, ✓ -0.51, ✓ -0.93 | 4/5 | 26.8 |
| G18c | 3.114 | 4.015 | 4.045 | ✗ -6.68, ✓ -0.81, ✓ -0.39, ✓ -0.60, ✓ -0.28 | 4/5 | 19.2 |
| L9-10 | 3.123 | 4.015 | 4.046 | ✗ -8.08, ✓ -1.31, ✓ -1.67, ✓ -1.55, ✓ -1.26 | 4/5 | 18.2 |
| G12c | 3.117 | 4.004 | 4.039 | ✗ -5.96, ✓ -0.44, ✓ -0.56, ✓ -0.69, ✓ -0.62 | 4/5 | 16.7 |
| **G8a** | **3.093** | **4.001** | 4.042 | ✗ -5.51, ✓ -0.39, ✓ -0.59, ✓ -1.29, ✓ -1.18 | **4/5** | **15.0** |
| G6c | 3.101 | 4.010 | 4.040 | ✗ -6.19, ✓ -0.36, ✓ -0.40, ✗ -2.71, ✓ -1.19 | 3/5 | 14.1 |

At 32k the layouts are equal on loss (16-32k: 4.039-4.046). Every arm misses the key 29k back and finds the ones
22.9k back and closer, except G6c, which also misses the one 9.9k back. One book and five keys is a small sample: this
shows that 8 heads do not break 4× extrapolation, not a ranking. The measured time per 32k window drops 26.8 → 15.0 s
(1.8×) at 8 heads. The cost model below predicts 1.7× at 32k (209M → 124M MACs per token), so it holds. (The zero-shot layouts could not be scanned: `hybrid_int_gen` read next6-l8's own window.npy through
the symlinked checkpoint, so its zero-shot rows equal the as-is row and are left out.)

Reading the tables:

- **The continued training itself costs ~0.05 nats**, in every arm. The control G36 goes from 2.978 to 3.028 at 8k
  (3.058 → 3.110 at 1k). The lr goes back up from L8's final 26845 to 41959 and 4M tokens do not anneal it back;
  the trainer's own val sits at 3.18-3.19 through the run. So compare each arm with the trained control, not with
  the checkpoint. A real continued pretrain would have its own schedule; what matters is the difference between
  layouts at equal training. (Found later, 2026-10-30: the cost is trit E's update rate, not the lr. `lr=41959`
  made E's η / γ, which scale with lr_step / lr=, 6.4× L8's. With `lr=268435` and the same step lrs the G8a arm ends
  at 2.9818 at 8k, the zero-shot level: docs/next_pretraining.md "lr rewarm on continuation".)
- **G8a is the only reduced layout that costs ~nothing zero-shot** (+0.008 on books, pass key 92 %). Every layout
  without 4.6 and 2.2 costs +0.028 to +0.039 zero-shot and 0.007-0.012 after training, G18c and G12c included,
  though they keep twice as many heads. Two specific heads matter more than the count.
- **Measured selection beats the simple layout.** L9-10 (16 heads: all of layers 9 and 10, which hold all six copy
  heads) does no better than G6c on loss (+0.012) and loses mqar. Making 3 local-trained heads global and dropping
  4.6 / 2.2 costs more than the extra 10 heads give.
- **Recall at 8192 survives down to 8**: pass key 90-92 % for G36 / G12c / G8a, mqar 72-74 %. G6c and G18c lose
  ~8-10 points of pass key and ~10 of mqar. G18c's drop looks like noise on top of a real loss cost: it holds G12c's
  heads plus 0.0 / 0.2 / 0.3 / 0.4 / 3.5 / 11.6, and per depth 33 items give a standard error of ~8 points.
  The pass key's answer nll is higher for G8a (1.02 vs 0.62) although its accuracy is equal: it is less confident
  on the keys it misses.
- Statistics: books are 8 windows, paired, so the Δ column's ± is the paired standard error; 8k mix is 32 windows of
  valid.bin; the recall rates carry ~3 points of standard error at 99 items.

GPU time spent: pilot 0.1 h, zero-shot evaluations 6 × ~13 min = 1.3 h, training 2.6 h (6 arms × 512 steps,
21-35 min each), trained evaluations 1.3 h, 32k scans 0.3 h: **~5.6 GPU hours**. CPU: head statistics 0.3 h,
ablation 2.3 h (2 threads).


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

The far-copy score separates six retrieval heads from the rest by an order of magnitude: 9.4, 9.5, 10.2, 10.1, 10.4
and 9.6 (recall copy 0.079-0.019; the next, 10.0, 0.005). They are also the top six on long natural text. Far mass does
not identify them. Layer 0's eight global heads attend almost uniformly (81 % of their mass > 512 back, the most of
any head) but copy nothing; next-tier heads such as 3.5, 4.3 and 2.2 put 35-45 % of their mass beyond 2048 and also
copy nothing. A layout by far mass (as localwindow.py's per-head layout, which chose the 36) would keep the wrong heads.

| head | recall copy | long copy | long mass > 512 | long mass > 2048 |
| --- | --- | --- | --- | --- |
| 9.4 | 0.0786 | 0.1672 | 0.53 | 0.32 |
| 9.5 | 0.0591 | 0.1386 | 0.47 | 0.30 |
| 10.2 | 0.0395 | 0.0970 | 0.51 | 0.29 |
| 10.4 | 0.0339 | 0.0712 | 0.44 | 0.23 |
| 10.1 | 0.0326 | 0.0622 | 0.41 | 0.25 |
| 9.6 | 0.0193 | 0.0518 | 0.49 | 0.22 |
| 10.0 | 0.0054 | 0.0082 | 0.28 | 0.17 |
| 10.5 | 0.0032 | 0.0053 | 0.42 | 0.19 |
| 0.0-0.7 (each) | 0.0007 | 0.0009 | 0.81 | 0.54 |
| 4.6 | 0.0006 | 0.0006 | 0.54 | 0.23 |
| 2.2 | 0.0003 | 0.0005 | 0.57 | 0.46 |
| the other 20 | ≤ 0.003 | ≤ 0.009 | 0.19-0.57 | 0.12-0.36 |

**Ablation** (`globalheads.py ablate runs/next6-l8/step_03973 8192 2 3`). Each of the 36 global heads is made local
(W 512) alone, with no training, on 2 long train documents and 3 recall documents (passkey / mqar / bookqa) at 8192.
The table gives the loss change at positions ≥ 4096 of the long documents and at the far-copy targets of the recall
documents (490-781 positions each). ~2.3 h on 2 CPU threads.

| head | long, positions ≥ 4096 | recall, far-copy targets | long, all | recall, all |
| --- | --- | --- | --- | --- |
| **4.6** | +0.054 | +0.073 | +0.031 | +0.008 |
| 9.4 | +0.029 | +0.036 | +0.019 | +0.003 |
| 10.2 | +0.009 | +0.031 | +0.005 | +0.003 |
| 9.5 | +0.017 | +0.023 | +0.009 | +0.001 |
| 10.4 | +0.013 | +0.022 | +0.008 | +0.002 |
| 10.1 | +0.013 | +0.022 | +0.008 | +0.002 |
| **2.2** | +0.014 | +0.010 | +0.007 | +0.004 |
| 9.6 | +0.002 | +0.005 | +0.002 | +0.001 |
| the other 28 | -0.001 to +0.004 | -0.008 to +0.002 | -0.001 to +0.002 | -0.002 to +0.001 |

The six copy heads are six of the top eight, and only two more heads matter: 4.6 (the largest single cost of all)
and 2.2. Neither copies; they are far-reaching heads that the retrieval heads above them depend on. The other 28
global heads, layer 0's eight included, cost nothing measurable one at a time. This came in after the first arms
were queued, hence the extra arm G8a = G6c + 4.6 + 2.2.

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
| G8a | by the ablation: G6c + 4.6 + 2.2 | 0 0 1 0 1 0 0 0 0 3 3 0 |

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
| **8 (G8a)** | **300M** | **67 %** | **3.3×** | **~12 min** |
| 6 | 250M | 60 % | 4.0× | ~10 min |
| 0 | 99M | 0 % | 10× | (no long-range retrieval) |

The 40 min is next6-l8's measured time per 262144-token window on the M4 Pro's GPU (`ctx256k_gpu.py`, docs/lfm3.md
on PR #180). Below 6 global heads the matrices and the local heads (~100M MACs per token) take over, so each further
head buys little: 6 → 3 is 250M → 175M (1.4×). The K / V cache of the global heads shrinks the same way, 6 / 36 of
today's. At 8k the global heads are a smaller share: training throughput at 8192 × 1 went from 1,931 tok/s (36 global)
to 2,964 tok/s (6 global) in the pilot (12 steps each); over the arms' 512 steps, 1,993 (36) → 3,144 (8). Measured
prefill at 32k (`hybrid_int_gen scan=`, the time per window): 26.8 s at 36 heads, 15.0 s at 8 (1.8×). The model predicts 1.7× at 32k (209M → 124M), which is good support for its
256k numbers.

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
