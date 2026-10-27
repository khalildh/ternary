# Growth and experts: what was measured

Measurements from one session (2026-10-22/23) on an RTX 2080 SUPER. Two questions: does the exact growth of
[grow.md](grow.md) pay for itself, and does the exact expert upcycling of [next_pretraining.md](next_pretraining.md)
pay for itself. Growth does; experts do not, at this scale.

Every growth below passed `--check`: the grown checkpoint's logits equal the source's integer for integer
(11,337,408 logits at d64, 1,259,712 at d32). So every gap in these tables is training dynamics and optimizer
state, never an approximation.

Validation is the **full** validation set (4M tokens at V=177147, 2M at V=19683), not the 409k slice the trainer
prints, which reads about 0.05 optimistic.

## 1. Growth pays, on compute

### d64, V=177147, fineweb-edu

| rung | stable phase before growing | grown | un-grown control | gain |
| --- | --- | --- | --- | --- |
| L2 -> L4 | 150M at L2 | 5.3724 | 5.5051 | **+0.133** |
| L4 -> L8 | 50M at L4 | 5.2776 | 5.3593 | **+0.082** |
| L4 -> L8 | 150M at L4 | 5.2560 | 5.3325 | **+0.0765** |

The control is the same checkpoint, branched with the same `decay_tokens` over the same data order (`branch=`
replays the data PRNG), so the only difference is the added depth.

Tripling the stable phase before the second rung left the gain unchanged, so the shrinkage between rungs is
depth saturation and **not** growth timing.

### d32, V=19683 (a cheap proxy: a four-rung ladder runs in 15 minutes)

| rung | `--opt keep` | `--opt reset` |
| --- | --- | --- |
| L1 -> L2 | +0.0534 | +0.0542 |
| L2 -> L4 | +0.0412 | +0.0381 |
| L4 -> L8 | +0.0364 | +0.0245 |
| L8 -> L16 | +0.0280 | +0.0233 |
| total | **0.1590** | 0.1401 |

Keeping the optimizer state wins, by more as the model deepens (more carried tensors to lose). Single seed, and
the per-rung differences are 0.003..0.012, so the total is the trustworthy part, not any one row.

No cliff: the gain still decays smoothly at L8 -> L16. But the proxy is not calibrated -- its gains are ~2.5x
smaller than d64's, and it decays ~0.8 per rung where d64 decays ~0.6.

## 2. Growth vs training the final size from scratch

The ladder's path to d32 L16: 12M at L1, 12M at L2, 12M at L4, 12M at L8, then a 6M decay at L16.

| model | tokens | wall | val(2M) |
| --- | --- | --- | --- |
| grown L1 -> L16 | 54M | 484.7 s | 5.5794 |
| L16 from scratch, equal tokens | 54M | 1271.8 s | 5.5627 |
| L16 from scratch, equal compute | 17.25M | 410.6 s | 5.6844 |

**Growth buys compute, not data.** Given the same tokens, starting big is slightly better (0.017) at 2.6x the
wall-clock. Interpolating the two from-scratch points, reaching the grown model's loss from scratch costs about
1090 s against 485 s: a **~2.25x saving**, close to G_stack's reported 54.6% speedup at 7B. Section 3 measures
the same thing on a different path and gets 2.14x, so ~2x is the figure that replicates.

## 3. Width first, then depth

Residual width via `--dmodel` (base width D0 stays at the source's, L2 fixed, d32 V19683):

| rung | gain |
| --- | --- |
| d32 -> d64 | **+0.0991** |
| d64 -> d128 | +0.0163 |

Width saturates in one doubling where depth decays slowly. Ordering the two:

| path | tokens | wall | val(2M) |
| --- | --- | --- | --- |
| depth only, d32 L1 -> L16 | 54M | 484.7 s | 5.5794 |
| width first, d32 L1 -> d64 -> L2 -> L4 | 42M | 246.5 s | **5.3816** |
| d64 L4 from scratch, equal tokens | 42M | 485.2 s | 5.3911 |
| d64 L4 from scratch, equal wall | 23M | 259.5 s | 5.4627 |

Width first is 0.198 better than depth only, on half the wall-clock and 22% fewer tokens. **Almost all of that
is the architecture, not the curriculum**: of the 0.198, training d64 L4 from scratch recovers 0.188 and growing
into it rather than starting at it is worth the remaining 0.0095. The lesson is that no amount of depth
compensates for starting too narrow -- d32 L16 and d64 L4 have equal body parameters (16,384 d-units) and the
wider, shallower one is far better.

What the curriculum is worth is compute, again about 2x. Growth reached 5.3816 in 246.5 s; from scratch 485.2 s
reaches only 5.3911, and interpolating the two from-scratch points, ~527 s would be needed to match it: a
**2.14x saving**, beside the 2.25x of section 2 measured a different way. At equal tokens the two comparisons
straddle zero (-0.017 in section 2, +0.0095 here).

The width path carries 2x the embedding of the depth path, so the depth-vs-width row is a fair compute
comparison and not a parameter-matched one. The from-scratch rows are matched in architecture exactly.

Why width is so cheap here: E is 99.5% of the parameters and widening d multiplies it, but an embedding is a
lookup. Measured, d64 L1 ran at 210k tok/s where a d^2 cost model predicts 132k.

The recipe this points to: **start narrow and shallow, take one width doubling early while it is cheap, then
spend the rest on depth.**

## 4. Experts do not pay at this scale

Six configurations, every one worse than dense at matched active compute (d64 V177147 unless noted):

| configuration | result |
| --- | --- |
| 3 experts, top-2, frozen router | 5.7922 vs dense F=36 5.4550 |
| 3 experts, top-2, trained router | 5.7594 (the router's gradient is worth +0.033) |
| 3 experts, top-1 | worse than top-2 (top-1 also halves active compute) |
| 6 experts, top-1 | better than 3 experts, still behind dense |
| 8 experts, top-2, unbiased gate, bal_rate 2 | plateau train 5.93 vs dense 5.77 / 5.84 |
| 16 x F=6, top-4, fine-grained | 5.9548 vs dense F=12 5.6549, and the gap *widened* during training |

Upcycling a saturated dense model (R0) into 3 experts recovered to its starting point and no further: 5.8670 ->
5.8347 -> 5.8219 over 123M tokens, against the dense 5.8151 it was converted from.

This is what the scaling literature predicts. At 10-20M active parameters MoEs lose to dense until roughly 400
tokens per parameter; these runs are at 10-100.

**Two bugs found on the way, both invisible in the loss curve.** The router scored every token against an
all-zero vector -- it read `X.MQ[l]`, which only the CPU reference path writes -- so every token in a batch took
the same expert pair, rotating each step as the balancing bias fed back. Per layer the counts were
`[N*64, N*64, 0]`. The 64 is the second bug: `route_top2` ran one thread per token but was launched with 64 per
group, so its count atomic fired 64 times.

The signature was readable in the bias all along and was misread as health: a three-way rotation decrements two
experts and increments one per step, predicting -16 * 10000/3 = -53,333 after 10,000 steps against -53,856
measured.

Re-evaluating a checkpoint trained under the broken router with routing fixed moved it from 5.8219 to 5.7622, so
the diverged experts do carry complementary information that working routing can use.

Not measured: the exact zero-code expert skip, and therefore throughput. The expert path is deliberately
compute-dense -- every expert's GEMM runs over every token. Not worth building while quality is 0.3 behind.

## 5. Two incidental findings

**A row-scale runaway kills long runs** (`wcap=`, see [integer_trainer.md](integer_trainer.md)). Dense F=12
died at 51.7M tokens on the 2^29 guard. One row: layer 1 QKV row 89 (K row 25), 24x the median scale for that
tensor, clipping ~20 values a step for thousands of steps. Textbook attention logit growth; the same
architecture survived 235M tokens under a 10x longer warmup.

**A group map built for another corpus was in use, and rebuilding it made things worse.** The map in
`terndata/next/` put 21.16% of fineweb-edu's probability mass in one of 243 groups (entropy 3.5694 of a possible
5.4931). Rebuilt from fineweb-edu's own frequencies it reaches 5.1286 with 4.33% in the heaviest group -- and
trains about 0.10 *worse* at matched tokens. Total unigram entropy is 7.6713 either way; the map only decides
how it splits between the head's two levels, and the easy-group/hard-token split suits a d64 model better.

## Open

- A third from-scratch point, to firm up the 2.25x (it rests on two-point interpolation).
- Seeds. Everything here is single-seed; only the 0.198 of section 3 is far above any noise scale seen.
- FFN width (`--ffn`) as a growth axis, and the three axes combined in one call.
- Whether the d32 proxy's ordering result (section 3) holds at d64.
