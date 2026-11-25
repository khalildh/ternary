# Thirteen speedup ideas from category theory and algebra, checked

**Status: small / synthetic.** Every number below was derived from the code and the docs, or measured on tiny random
or synthetic models on a 4-core x86 container (no GPU, no `data/`, no trained checkpoint). Nothing was timed on the
Mac. Each section ends with the cheapest measurement that would settle it there.

The question was whether ideas from category theory (lenses, monoids, functors, string diagrams, linear types, gauge
symmetries, semirings) give the integer hybrid trainer or decoder a speedup. The answer: none is a large exact win on
the code as it stands; what the checks found instead is where the time goes and three things worth doing. Scripts and
raw results: `scripts/research_ct/` (one directory per idea; every script says what it is and runs from the repo).

Reference profile (docs/gpu_training.md "Profiling the hybrid trainer", d768 L12 V32768, 4 x 1024 tokens, 986 ms):
cube GEMMs 24%, attention backward `attn_r` 21% (int64 sums on the ALUs), attention forward 12%, head 11%, qkv 8.6%,
quantizers 6.3%, rule 3.7%.

## Summary

| idea | verdict | realistic payoff | directory |
|---|---|---|---|
| 1. proved bit widths (Galois connections / interval analysis) | the kernels already pick the narrow path per 32-key slice at run time; static worst-case bounds are 7-10 bits looser; attention looks load-bound, not pass-bound | unknown until timed | `bitwidths/` |
| 2. fused flash-style attention (attention as a monoid fold) | bit-exact with no spec change (prototype matches on every mask), but 13 score-sized products instead of 6; `attn=recompute` already has most of the memory | ~0 | `fused_attn/` |
| 3. factored cube (string diagram of C(a (x) b)) | no exact free speedup; a trained C is near full rank, so only a CP / sparse cube trained from scratch | <= 1.29x per step, quality unknown | `cube_rank/` |
| 4. cheaper backward maps (learners as lenses) | narrow error operands save ~0% in the GEMMs; ternary dX / sign dW lose; int8 stochastic dO, dS' in the attention backward is free in quality | 1.1-1.25x | `backward_maps/` |
| 5. linear types in tern | buffers are already planned by hand; what remains is live by definition | 0 | (no script) |
| 6a. exact chunked scan for delta-rule attention (monoid) | the spec rounds every token, so steps don't associate; an exact product needs bignums; no model the repo runs uses the layer | 0 | `linear_scan/la.py` |
| 6b. incremental weight compilation (change actions) | local updates are plausible, but the compiled code is 8x slower than a VNNI GEMV | 0 | `linear_scan/wc.py` |
| 7. integer Strassen | exact, but the pair-code operand (2025) has no headroom in half, and the traffic eats the 12.5% per level elsewhere | <= 0.15% | `strassen/` |
| 8. softmax-free integer attention (change of semiring) | **ReLU/T beat the integer softmax on a copy task, 3 seeds; 1 + 1 fused passes, no row statistics** | attention is 37% of the step; unknown at scale | `relu_attn/` |
| 9. the code-rotation gauge | 6322 of 5M FFN parameters are gauge; every structured W_xy loses loss | 0 | `gauge/` |
| 10. kernel fusion (string-diagram rewriting of the batch) | most cheap fusions are done; the rest is dsoft into attn_r's loads and small merges | 2-3% | `fusion/` |
| 11. rematerialization (lens factorization) | exact and cheap (6.4% recompute for 0.77 GB), but batch 8 already fits in 24 GB and gains only 3-6% per token | 3-6% via batch 8 | (no script) |
| 12. draft-model speculative decoding (exact verifier) | the verify pass is the bottleneck: a d384 draft ~1.1x; free n-gram drafts 1.5-1.9x on greedy output; needs a k-row verify kernel | 1.1x / 1.5-1.9x | `speculative/` |
| 13. tree / product head (products) | already done: the two-level head removes ~99% of the head's products; deeper trees and product heads lose quality | profile `head=two` at d768 / 32768: ~10% | `head/` |

## What to do, cheapest first

1. **Profile `head=two` on the d768 L12 V32768 model.** No new code. It has only been profiled at d512 / d64 and at
   3^11. Expect ~107 ms of the 986 ms step gone minus the embedding rule. Then a 2-layer d768 arm, flat vs two-level
   with context groups (`scripts/research/groupmap.py`), to check the quality stays within ~0.03 nats.
2. **One profiling session on the attention kernels** (`TERN_GPU_BATCH_PROF=3`, d768, idle GPU), timing only:
   `attn_v` with its piece count forced to 1 (the marginal cost of a matrix-unit pass); `attn_r` reading int8 dS'
   (the loads' share); one extra `attn_s` pass (the recompute's price); `dsoft`'s ms per GB (the bandwidth
   assumption behind the fusions). These settle ideas 1, 2, 4 and 10 together. If loads dominate, add an int8
   stochastic dO / dS' option to `attn_bwd` (spec and kernels) and train ~1M tokens on 3 seeds against the exact
   baseline.
3. **ReLU/T attention at d192, 4 layers, seq 256, TinyStories, ~10M tokens** vs softmax (the patch is
   `scripts/research_ct/relu_attn/exp.py`, applied to `IH.attend` / `IH.attn_bwd` at runtime). If it holds within
   ~0.02 nats, port it to `tern/gpu/iattn.tern` (max / shift in place of iexp and the division; no m, Ss, rd) and
   time the fused kernel at 4-8k.

Then, if wanted: the cube's `codegate=topk` A/B (`scripts/research_codegate/ab.sh`, prepared) with a CP-256 arm;
prompt-lookup n-gram drafts on next6 greedy (`hybrid_int_gen spec=1 oracle=`), after timing `pass_rows` for 4-8 rows.

## The checks

### 1. Proved bit widths

Operand formats (tern/intref_hybrid.py): P Q15 uint16; q, k^ Q12 clamped to +-(2^20-1); dO Q24 int32 (satc); dS' <=
2^28.8 at DH 96. Worst-case pass counts on the matrix units (fp16 pieces exact to 11 bits, fp32 sums exact below
2^24; `bitwidths/passes.py`):

| product | operand bits | limb passes at L 32 / 8 | RNS channels at L 32 / 8 |
|---|---|---|---|
| dQ = dS' k^ | 29 / 20 | 8 / 6 | 6 / 5 |
| dQ = (dS' s) t, KVQ 1 | 49 / 1 | 5 / 5 | 6 / 5 |
| dK = dS'^T q | 29 / 20 | 8 / 6 | 7 / 6 |
| dV = P^T dO | 16 / 31 | 6 / 6 | 6 / 5 |
| P v | 16 / 20 | 4 / 4 | 4 / 4 |

No int32-safe slice exists at worst case (a single product can exceed int32); the int32 path of `attn_r` is only
ever valid chosen at run time, which the kernel does per 32-key slice (`attn_r` mode: MA MB <= 2^26). Measured on a
random-init spec model (D 192, 2 layers, 8 steps; `bitwidths/measure.py`): values 7-10 bits below worst case; with
per-slice limbs 3-4 passes for dQ / dK / dV, ~2 for P v. Residue channels save at most 1-2 passes on dK / dV and lose
wherever one operand is the ternary level. `tern/std/prove.tern` handles linear facts only, not products or shifts.

The finding that matters: `attn_v` already runs on the matrix units with 2-3 dynamic passes at ~0.33 T multiply-adds/s,
the same rate as the ALU `attn_r` (~0.30 T/s), so loads and piece splitting likely dominate, not the pass count
(inferred from the profile's ms, not profiled).

### 2. Fused attention

P needs the row max and the complete row sum before any probability is known (`qprobs`: a rounded division by Ss),
and `iexp` is a polynomial with a final rshr, so iexp(a + b) != iexp(a) iexp(b): no online rescale. The forward is 3
key passes (max, sum, P v: the existing `attend_3pass`); the backward's row term rd = rshr(sum p dP, 15) is not
FlashAttention-2's rowsum(dO o O) (rd != D on 1-2% of rows, by up to 140), so it needs its own pass. Statistics per
row: m, Ss (forward), rd (backward). `fused_attn/flash_proto.py` tiles queries and keys, skips masked tiles, and
matches `attend` / `attn_bwd` bit for bit on causal (tiles 16x16, 7x13, 32x8, 70x70), full, block, bd3 (`mixed=`),
local windows with sinks, and KVQ 1 at T 200. This is the design of the old trainer's `tern/gpu/iattn.tern`.

Cost at d768 B4 T1024: 13 score-sized products per layer instead of 6 (~185 ms per step at `attn_s`'s rate) against
the saved loads of int64 dS' and P (~half of `attn_r`'s ~210 ms): net about zero. Memory: `attn=recompute` already
takes the heap 6.7 -> 5.4 GB; a fused kernel removes the remaining ~0.8-0.9 GB of chunk scratch. An inexact variant
rd' = rshr(dO acc, 27) matches rd on 99.3-99.6% of rows (off by at most 1) and removes two passes, but changes the
training bits (`fused_attn/dcheck.py`).

### 3. Factored cube

Every contraction order of the forward, dX and dW costs D F^2 per token; no symmetry (the halves are distinct, the
codes have no privileged basis); 4.7% of pairs are zero, skipped exactly only at decode. A rank-R CP cube costs
R (2F + D + 1): 20.7x fewer multiply-adds at R 256, at most ~1.29x per step. Trained C (docs/bilinear.md) has
effective rank 459-634 of 768 on the D unfolding and 76-79 of 80 on the code modes; CP-ALS on a random C captures
0.085 of the energy at R 256 (`cube_rank/rank.py`): converting a checkpoint is hopeless. At equal FLOPs
docs/transcoder.md's sparse codes beat a shrunken dense cube (FVU 0.285 vs 0.50); CP was never tried. A factored
cube trains with the existing GEMM kernels and srm (three `lin` GEMMs plus an exact int8 product), at the price of
one more rounding, and the exact bilinear attribution, `bilinear/`, `edit/`, `grow/` would need porting.

### 4. Cheaper backward maps

Backward-only work is ~66% of the step (attention backward 256 ms, dX GEMMs ~151, dW GEMMs ~150, quantizers 62, norm
backward 20). A 1-piece error operand saves ~0% in the GEMMs: every operand is already one half piece. Prior
measurements: docs/dw_variants.md (ternary dW +0.30 at 1M tokens, inside a 3.95-4.31 baseline spread), docs/rounding.md
(deterministic rounding stagnates), docs/sam.md (SAM costs as much as a backward), docs/research_q2_readout_credit.md
(readout credit 3.2x a backprop step). Spec Trainer, V64 D64 2 layers, B8 x T32, Markov + copy corpus, 200 steps, 3
seeds (`backward_maps/exp.py`, `backward_maps_runs.jsonl`; seed spread ~0.02):

| variant | mean loss |
|---|---|
| base | 1.727 |
| int8 stochastic dO in attention | 1.727 |
| ternary stochastic dO in attention | 1.736 |
| ternary unbiased dW errors | 1.779 |
| ternary unbiased dX errors | 2.085 |
| thresholded ternary dW (dw_variants' rule) | 2.845 |

Int8 dO / dS' in `attn_r` would cut its int64 traffic 8x and allow matrix-unit passes: perhaps 10-20% of the step
with the fused backward.

### 5. Linear types

Step buffers live in `Ctx` / `GBufs` and are allocated once (examples/hybrid_int_model.tern), written in place, with
scratch shared across layers; the GPU batch pins kernel inputs until the wait. Uniqueness inference through records,
lists, views and the deferred batch would conclude "shared" almost everywhere; annotations mean new syntax, the type
checker in tern/compiler.py and its byte-identical mirror in tc/*.tern. What it could alias by hand: 0.3-0.5 GB.

### 6. Linear-attention scan; incremental weight compilation

`linear/intref.py` rounds per token (the decay rshr(A S, 16), the read, the write): a chunked WY scan matches the
unrounded recurrence within 0.5 LSB but the spec on 0.6% of outputs (`linear_scan/la.py`, T 256, dk 32). beta must be
a Q16 fraction (an integer beta is unstable past 2 nonzeros), so the exact chunk product grows 64 bits per step
(1024 bits at chunk 16). Making the chunked algorithm the spec (round at chunk boundaries) would be exact and keep
decoding exact, at more work per token than the sequential form; only prefill gains (parallel, matmul-shaped). The
hybrid has no linear attention; gated-delta heads are an undecided proposal (docs/next_pretraining.md).

`tern/wcomp.py`'s plan (per-block tables, greedy signed-pair CSE) updates locally under a flip (one table node; 63589
-> 63590 additions after 0.04% flips), but 0.04-0.1% of trits per step touch half the rows at 1024^2, and the compiled
code is 8x slower than an AVX-512 VNNI GEMV at batch 1 (docs/weight_compiler.md), so there is nothing to make
incremental (`linear_scan/wc.py`).

### 7. Integer Strassen

Strassen-Winograd is bit-exact on all five GEMM shapes (`strassen/strassen.py`, numpy, 1/8 scale). Growth: +1 bit per
operand per level (classical), +2 (Winograd). xy16 (|.| <= 2025) fails the half piece's 2048 at any level, so the cube
forward and dW are out; int8 operands take 1-2 levels, but 7 quarter partials written and read (4.5x the int32 output
traffic) plus the operand sums cost more than the 12.5% at K 768 (cube dX, qkv, o, xy, head forward / dW); only head
dX (K 32768) nets ~1.4 ms of a 970 ms step, and the fused epilogues would move to a combine pass.

### 8. Softmax-free integer attention

Three variants on the spec, patched at runtime (`relu_attn/exp.py`; D 64, 2 layers, 4 heads of 32, Markov + copy
corpus, 3 seeds; the Markov half of the loss is identical across variants, so the differences are the attention's):

| variant | passes (fwd + bwd) | per row | T 32, 400 steps | T 64, 300 steps |
|---|---|---|---|---|
| integer softmax (base) | 3 + 2 | m, Ss, rd | 1.333 +- 0.011 | 1.424 +- 0.026 |
| ReLU/T: p = rshr(max(S, 0), 1 + log2 T) | 1 + 1 | nothing | **1.222 +- 0.018** | **1.226 +- 0.067** |
| top-k ReLU, k 4 | 1 streaming + k gathers; bwd O(k) | k + 1 pairs | 1.266 +- 0.052 | 1.363 +- 0.040 |
| ReLU / row sum | 1 + 2 | Z, rd | 1.495 +- 0.019 | - |

Caveats: not drop-in for trained checkpoints (docs/next_pretraining.md lists softmax-free attention as deferred); the
weights don't sum to 1, so the output scale drifts with the scores (the per-token `quant(O)` absorbed it here); the
shift ties the weights to T (W for local heads; at T 8192 a 13-bit shift on Q16 scores leaves ~3 bits per key, so
scores or p need more bits); rows with every score <= 0 output zero (sinks or a bias); sharp exact recall at long
context, softmax's strength, is untested (Wortsman et al. found ReLU/L needs qk-layernorm at scale).

### 9. The code-rotation gauge

In float the FFN is invariant under (P_x, P_y, C_d) -> (R P_x, S P_y, R C_d S^T), (R, S) in O(F) x O(F), plus a common
scale per half: dimension F(F-1) + 2 = 6322 at F 80, 5.1% of W_xy and 0.125% of the FFN. In the integers only signed
permutations are exact (0.2-0.36% RMS from rshr ties); a random rotation with compensation changes the output by
1.5-1.9% RMS after int8 requantization (`gauge/gauge.py`). No block structure in C is reachable (x (x) y is dense in
every basis; at most F(F-1) of D F^2 entries can be zeroed). Structured W_xy on the spec (`gauge/exp.py`, 3 seeds, 160
steps): base 1.825 +- 0.005; block-diagonal 1.844; D/4-sparse 1.852; tied P_y = S P_x 1.926, for <= 1.7% of a layer's
compute. The gauge's use is interpretability (rotate codes to an SAE / SVD basis, compensate in C).

### 10. Kernel fusion

`fusion/launches.txt` lists every launch site of examples/hybrid_int_model.tern with its enclosing function (~55 per
layer plus attention chunks, head and rule = ~838). Already fused: GEMM epilogues (rescale, clamp, residual), the
5-pass cross-entropy, `codes` (5 outputs), `norm_fwd` with its quant. Remaining (bytes at ~270 GB/s, causal halves
the T x T arrays): dsoft into `attn_r`'s loads (no int64 DS array; 10-15 ms), norm_bwd + colsum_part (4.5 ms, 24
launches), dw_conv into the dW GEMM epilogue (2.6 ms), rope_bwd folded into the quantizer reads (2.2 ms), small
elementwise merges (~1 ms): 20-25 ms of 986, 2-2.5%. Blocked by reductions: softmax into attn_s (no online rescale),
dcodes into the cube dX epilogue (int64 sums across column tiles; Metal atomics are 32-bit).

### 11. Rematerialization

Kept per layer at N 4096 (examples/hybrid_int_model.tern `ctx` / `gbufs`): X int32 12.6 MB, XM 12.6, QKV int32 37.7,
AH halves 18.9, KN + SKV 6.8, PC / C8 / small 3.6: 92 MB per layer, 1.11 GB over 12; stored P is uint16, 0.8 GB; XY
pair codes are already not stored on the GPU (one shared XH buffer, rewritten in the backward). The forward is
deterministic (the counter-based `prng_key` is used only in the backward), so any recompute is bit-exact. Keeping
X, the attention output and the code buffers (22.5 MB per layer) and recomputing norms, the qkv and o GEMMs and RoPE
into one 70 MB working set saves ~0.77 GB for ~63 ms (6.4%); whole-layer recompute costs 26%; a sqrt schedule is
pointless (storing X per layer is free). Free: 113 MB of int8 buffers only the CPU path uses, and ~0.3 GB of k^ / v^
duplicated between QKV and KN / SKV. Batch 8 with `attn=recompute` is ~11.7 GB on the 24 GB Mac (fits on an idle
machine); everything large scales linearly in B, so the per-token gain is +3-6% (the rule, waits, tails) at half the
updates per token.

### 12. Draft-model speculative decoding

`Dec.drafted` (examples/hybrid_int_decode.tern) accepts draft i while the integer sampler re-run on verify row i-1
with PRNG counter = position reproduces it: bit-identical to plain AR at any temperature; rollback is `pos`. Measured
(docs/diffusion.md "Generation on next6"): self-drafting runs at 0.49x AR because a `pass_rows` pass of 8-16 rows runs
the batched prefill's GEMM path (~3.5 AR steps, even for 1 row). `speculative/spec_draft_verify.py` (spec decoder, CPU):
48/48 runs of a random d32 L3 model verifying drafts from a random d16 L1 hybrid, an oracle and junk, at several
temperatures and top-k, equal plain `generate()` token for token. `speculative/speedup_model.py` (E = (1 - a^k) / (1 -
a), cost (k-1) c + V(k)): with today's verify pass every drafter is < 1x; with an mv-path k-row verify (1 + 0.16 per
row) a d192 / d384 draft gives 1.10-1.12x, early exit 0.99x, n-gram drafts 1.48x (greedy next6 repeats 4-grams at
0.6; 1.12x on non-looping text); at temperature 0.7 everything is <= 1.08x. Missing: the k-row causal mv verify
kernel; per-model globals in hybrid_int_model.tern moved into Cfg / Dec for a different-shape draft.

### 13. Tree / product head

| head at d768, V 32768 | rows per position | of the flat head's multiply-adds |
|---|---|---|
| flat | 32768 | 100% |
| two-level 128 x 256 (existing) | 384 | 1.2% |
| 3-way tree, depth 10 | 30 | 0.09% |
| 181 x 181 product | 362 | 1.1% |

The product head is strictly weaker (log p(v) = f(a) + g(b)). Quality: docs/trit_tree.md (every 3-way tree loses
~0.1 bits/byte whatever the grouping), docs/byte_level.md "Factored output heads" (two-level at or near flat parity,
trees behind), the literature (deep hierarchical softmax loses, class-based and adaptive softmax don't). Tiny char LM
(`head/headtest.py`, V 64, 3 seeds, val nats/char): flat 2.547 +- 0.002; two-level 8 x 8 2.585; 4-way tree 2.593;
8 x 8 product 2.993. Decode is dispatch-bound (flat 580 vs two-level 573 tok/s), so a 10-level tree is slower unless
fused. What still grows with V after the two-level head is the per-step rule over every E row. `head=two` at d768 /
32768 has not been profiled.
